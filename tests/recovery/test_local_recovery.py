"""本地恢复层：远端已提交的版本在本地留一份热副本，回退时零下载直接读。

两条判据：

- 本地恢复层由 :func:`commit.gc.collect` 的 ``keep_local`` 决定（默认 1）：只保留
  「远端已有版本 ``COMMIT`` + 本 rank 已上传」的最近一代；
- 恢复端 :func:`api.load_checkpoint` 先看本地这份能不能用（:func:`api.local_copy_available`），
  能用就直接读、不下载；不能用（没留、缺文件、覆盖不全）就回落整份下载。

两件事合起来才是「回退时直接用本地文件」：只有远端同一代也有版本 ``COMMIT`` 时本地这份
才是热副本，不是唯一副本。
"""

from __future__ import annotations

import shutil
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pytest
import sim
from ckpt_helpers import cpu_tensor

import api as ckpt
import dist
from commit.gc import LOCAL
from commit.local import read_commit, version_key
from core import ChecksumError
from core.region import Region
from planner.save_plan import ShardSource, default_writer
from storage.local import LocalStorage
from storage.upload import (
    NO_LOCAL_COPY,
    PARTIAL_LOCAL_COPY,
    REMOTE_NOT_COMMITTED,
    REUSABLE,
    SOURCE_LOCAL,
    SOURCE_OBJECT,
)

DEVICE = "cuda:0"
STEP = 1


@pytest.fixture
def published(state, tmp_path):
    """本地保存 → 上传 → rank 0 提交版本 → 跑一次默认窗口的回收。"""
    local = tmp_path / "local"
    remote = LocalStorage(tmp_path / "remote", conditional_writes=True)
    ckpt.save_local(sim.to_device(state.step_once(), device=DEVICE), local, step=STEP)
    ckpt.upload_local(local, remote, step=STEP, rank=0)
    ckpt.finalize_upload(remote, step=STEP, ranks=[0], layout={"tp": 1})
    report = ckpt.gc_local(local, remote, rank=0, dry_run=False)
    return local, remote, report


def test_committed_version_is_reused_from_local(published) -> None:
    """回收之后本地还留着这一代，恢复时零下载直接读，数据与下载路径逐张量一致。"""
    local, remote, report = published

    assert report.recovery_steps() == (STEP,)
    assert (local / version_key(STEP)).is_dir()

    check = ckpt.local_copy_available(local, remote, step=STEP)
    assert check.usable and check.reason == REUSABLE
    assert check.step == STEP

    reused = ckpt.load_checkpoint(remote, local_root=local, step=STEP, device=DEVICE)
    assert reused.source == SOURCE_LOCAL
    assert reused.download_bytes == 0
    assert reused.local_staging is None

    downloaded = ckpt.load_object(remote, step=STEP, device=DEVICE)
    assert reused.tensors.keys() == downloaded.tensors.keys()
    for name, tensor in reused.tensors.items():
        np.testing.assert_array_equal(tensor.numpy(), downloaded.tensors[name].numpy())


def test_missing_local_copy_falls_back_to_download(published) -> None:
    """本地没留这一代：判定为不可用，恢复自动回落到整份下载。"""
    local, remote, _ = published
    shutil.rmtree(local / version_key(STEP))

    check = ckpt.local_copy_available(local, remote, step=STEP)
    assert not check.usable and check.reason == NO_LOCAL_COPY

    report = ckpt.load_checkpoint(remote, local_root=local, step=STEP, device=DEVICE)
    assert report.source == SOURCE_OBJECT
    assert report.download_bytes > 0
    assert report.local_staging is not None


def test_keep_local_zero_leaves_no_recovery_copy(state, tmp_path) -> None:
    """``keep_local=0`` 回到「上传完即删」：本地清空，恢复只能下载。"""
    local = tmp_path / "local"
    remote = LocalStorage(tmp_path / "remote", conditional_writes=True)
    ckpt.save_local(sim.to_device(state.step_once(), device=DEVICE), local, step=STEP)
    ckpt.upload_local(local, remote, step=STEP, rank=0)
    ckpt.finalize_upload(remote, step=STEP, ranks=[0], layout={"tp": 1})

    report = ckpt.gc_local(local, remote, rank=0, dry_run=False, keep_local=0)

    assert report.steps_for(LOCAL) == (STEP,)
    assert report.recovery_steps() == ()
    assert not (local / version_key(STEP)).exists()

    loaded = ckpt.load_checkpoint(remote, local_root=local, step=STEP, device=DEVICE)
    assert loaded.source == SOURCE_OBJECT


def test_prefer_local_false_forces_download(published) -> None:
    """强制走下载：热副本还在，但这次不用它。"""
    local, remote, _ = published

    report = ckpt.load_checkpoint(
        remote, local_root=local, step=STEP, device=DEVICE, prefer_local=False
    )

    assert report.source == SOURCE_OBJECT
    assert report.download_bytes > 0


def test_local_copy_without_remote_commit_is_never_used(state, tmp_path) -> None:
    """远端还没写版本 ``COMMIT``：本地这份可能是唯一副本，不能当热副本读。"""
    local = tmp_path / "local"
    remote = LocalStorage(tmp_path / "remote", conditional_writes=True)
    ckpt.save_local(sim.to_device(state.step_once(), device=DEVICE), local, step=STEP)

    check = ckpt.local_copy_available(local, remote, step=STEP)

    assert not check.usable and check.reason == REMOTE_NOT_COMMITTED
    assert (local / version_key(STEP) / "COMMIT").is_file(), "本地版本本身没被动过"


def test_partial_local_copy_falls_back_to_download(state, tmp_path) -> None:
    """本地只有本 rank 的分片：全局覆盖校验不过，不能当热副本，必须回落下载。"""
    local = tmp_path / "local"
    remote = LocalStorage(tmp_path / "remote", conditional_writes=True)
    dims = sim.column_dims(state)
    tensors = sim.tensors_for_rank(state, rank=0, tp=2, dims=dims, device=DEVICE)
    sources = sim.sources_for_rank(state, rank=0, tp=2, dims=dims)
    ckpt.save_local(
        tensors,
        local,
        step=STEP,
        rank=0,
        sources=sources,
        layout={"tp": 2, "tp_rank": 0},
    )
    ckpt.upload_local(local, remote, step=STEP, rank=0)
    ckpt.finalize_upload(remote, step=STEP, ranks=[0], layout={"tp": 2})

    check = ckpt.local_copy_available(
        local, remote, step=STEP, tp=2, tp_rank=0, shard_dims=dims
    )

    assert not check.usable and check.reason == PARTIAL_LOCAL_COPY
    assert (local / version_key(STEP) / "COMMIT").is_file(), "本地版本本身没被动过"


def test_corrupted_local_index_falls_back_to_download(published) -> None:
    """本地索引坏了（这里是把文件截断）：回落到下载，而不是拿坏索引去读。"""
    local, remote, _ = published
    metadata = local / version_key(STEP) / ".metadata"
    metadata.write_bytes(metadata.read_bytes()[:16])

    check = ckpt.local_copy_available(local, remote, step=STEP)
    assert not check.usable and check.reason == PARTIAL_LOCAL_COPY

    with pytest.warns(RuntimeWarning, match="partial_local_copy"):
        report = ckpt.load_checkpoint(remote, local_root=local, step=STEP, device=DEVICE)
    assert report.source == SOURCE_OBJECT


def test_multirank_hot_copy_never_returns_incomplete_fqn_subset(tmp_path: Path) -> None:
    remote = LocalStorage(tmp_path / "remote", conditional_writes=True)
    r0, r1 = tmp_path / "r0", tmp_path / "r1"
    x = np.ones((4, 4), dtype=np.float32)
    y = np.full((4, 4), 2.0, dtype=np.float32)

    ckpt.save_local({"x": cpu_tensor("x", x)}, r0, step=1, rank=0)
    ckpt.save_local({"y": cpu_tensor("y", y)}, r1, step=1, rank=1)
    gen = ckpt.begin_upload(remote, step=1, ranks=[0, 1])
    ckpt.upload_local(r0, remote, step=1, rank=0, generation=gen)
    ckpt.upload_local(r1, remote, step=1, rank=1, generation=gen)
    ckpt.finalize_upload(remote, step=1, ranks=[0, 1], generation=gen)

    rep = ckpt.load_checkpoint(remote, local_root=r0, step=1, device="cpu", prefer_local=True)
    assert rep.source == SOURCE_OBJECT
    assert sorted(rep.tensors.keys()) == ["x", "y"]


def test_bad_remote_l2_preserves_local_copy(tmp_path):
    from storage.upload import rank_commit_key

    remote = LocalStorage(tmp_path / "remote", conditional_writes=True)
    root = tmp_path / "local"
    ckpt.save_local({"x": cpu_tensor("x", np.ones(4, "f"))}, root, step=1)
    gen = ckpt.begin_upload(remote, step=1, ranks=[0])
    ckpt.upload_local(root, remote, step=1, rank=0, generation=gen)
    ckpt.finalize_upload(remote, step=1, ranks=[0], generation=gen)
    marker = remote.path_for(rank_commit_key(1, 0, gen))
    original = marker.read_bytes()
    crc = read_commit(LocalStorage(root), 1).metadata_crc32c.encode()
    marker.write_bytes(original.replace(crc, b"00000000"))
    with pytest.raises(ChecksumError):
        ckpt.load_checkpoint(remote, step=1, local_root=root)
    marker.write_bytes(original)
    assert ckpt.load_checkpoint(remote, step=1, local_root=root).source == "local"


def test_complete_replica_can_serve_multirank_checkpoint(tmp_path):
    remote = LocalStorage(tmp_path / "remote", conditional_writes=True)
    gen = ckpt.begin_upload(remote, step=1, ranks=[0, 1])
    links = dist.ThreadedCollective.linked(2)

    def save(rank):
        src = ShardSource(fqn="x", global_shape=(4,), dtype="f32", region=Region((0,), (4,)),
                          replica_index=rank, n_replicas=2)
        root = tmp_path / str(rank)
        ckpt.save_local({"x": cpu_tensor("x", np.ones(4, "f"))}, root, step=1, sources=[src],
                        rank=rank, planner="gathered", collective=links[rank])
        ckpt.upload_local(root, remote, step=1, rank=rank, generation=gen)

    with ThreadPoolExecutor(2) as workers:
        list(workers.map(save, range(2)))
    ckpt.finalize_upload(remote, step=1, ranks=[0, 1], generation=gen)
    writer = default_writer("x", 2)
    result = ckpt.load_checkpoint(remote, step=1, local_root=tmp_path / str(writer))
    assert result.source == "local"
    np.testing.assert_array_equal(result.tensors["x"].numpy(), np.ones(4, "f"))
