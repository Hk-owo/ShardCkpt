"""对抗性审查报告 P0 / P1 / P2 专项回归测试。

覆盖核心复现场景：
- P0-01: 多 rank 热副本禁止静默返回不完整 FQN 子集
- P0-02: 同代等长不同内容重传拒绝伪幂等复用
- P0-03: 同文件跨分片相邻读不再绕过默认 CRC-32C 校验
- P0-04: 上传入口强制校验本地 L1 COMMIT 与 .metadata CRC，拒绝重新认证损坏元数据
- P0-05: 尾巴提升深度核验数据文件存在与大小，禁止提升缺数据坏代并删旧代
- P0-06: next_seq 正确剥离 step_N/ 前缀，杜绝 STATUS 删除后的代际 ABA
- P0-07: GC 删除前对 STATUS ETag 做条件 CAS fence，绝不误删刚提交 L3 的版本
- P0-08: 跨 rank dtype 冲突在规划与恢复合并两处均被显式拒绝
- P0-09: 单 rank 同 FQN 重复分片写项被拒绝，防止重复拷贝同一张量
- P0-10: 超过池 max_bytes 的请求立即报错，不永久等待
- P0-11 / P0-12 / P0-13: Native close 后操作报 ValueError、AlignedView buffer protocol 所有权安全
- P0-14: 重存已提交本地 step 被拒绝，原有效版本毫发无损
- P1-01: 多 rank 门闸 skipped_streak 绝不因本地提交时序不同而分歧
- P1-02: ThreadedCollective 超时后轮次永久失效，迟到 rank 无法完成旧轮次
- P1-04: 目录重命名 step_8 -> step_88 / read_status 步数错配必报 FormatError
- P1-08: cleanup_stale_multipart_uploads 绝不跨 run 中止其他作用域的 MPU
- P1-12: recv_msg 半帧超时自动关闭已接收的 SCM_RIGHTS fd（零泄漏）
- P2-01: DTensor 不整除 Shard(dim) 遵循 PyTorch torch.chunk 向上取整分块语义
"""

from __future__ import annotations

import gc
import os
import shutil
import socket
import threading
import time
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import numpy as np
import pytest

import api as ckpt
import dist
import native
from adapters.dtensor import describe
from async_ import (
    PinnedBufferPool,
    SnapshotError,
    SnapshotManager,
    Tensor,
    TriggerDecision,
    get_backend,
)
from commit.gc import collect
from commit.generation import FencedError, next_seq, read_status
from commit.local import read_commit
from core import ChecksumError, FormatError, PlanError
from core.index import CheckpointIndex, ShardMeta, TensorMeta
from core.metadata import Device
from core.region import Region, split
from planner.save_plan import ShardSource, plan_ranks
from saver.protocol import recv_msg
from types import SimpleNamespace
from storage.checksum import crc32c_chunks
from storage.local import LocalStorage
from storage.local_load import load_local
from storage.upload import SOURCE_OBJECT, data_key, promote_remote_tails


def _cpu_tensor(name: str, arr: np.ndarray, dtype: str = "f32") -> Tensor:
    spec = Device.parse("cpu")
    backend = get_backend(spec)
    raw = np.ascontiguousarray(arr).tobytes()
    buf = backend.allocate(len(raw))
    backend.copy_h2d(buf, memoryview(raw))
    return Tensor(
        name=name,
        buffer=buf,
        device=spec,
        dtype=dtype,
        shape=tuple(int(d) for d in arr.shape),
        backend=backend,
    )


def test_p0_01_multirank_hot_copy_never_returns_incomplete_fqn_subset(tmp_path: Path) -> None:
    remote = LocalStorage(tmp_path / "remote", conditional_writes=True)
    r0, r1 = tmp_path / "r0", tmp_path / "r1"
    x = np.ones((4, 4), dtype=np.float32)
    y = np.full((4, 4), 2.0, dtype=np.float32)

    ckpt.save_local({"x": _cpu_tensor("x", x)}, r0, step=1, rank=0)
    ckpt.save_local({"y": _cpu_tensor("y", y)}, r1, step=1, rank=1)
    gen = ckpt.begin_upload(remote, step=1, ranks=[0, 1])
    ckpt.upload_local(r0, remote, step=1, rank=0, generation=gen)
    ckpt.upload_local(r1, remote, step=1, rank=1, generation=gen)
    ckpt.finalize_upload(remote, step=1, ranks=[0, 1], generation=gen)

    rep = ckpt.load_checkpoint(remote, local_root=r0, step=1, device="cpu", prefer_local=True)
    assert rep.source == SOURCE_OBJECT
    assert sorted(rep.tensors.keys()) == ["x", "y"]


def test_p0_02_equal_length_different_content_reupload_is_rejected(tmp_path: Path) -> None:
    remote = LocalStorage(tmp_path / "remote", conditional_writes=True)
    d1, d2 = tmp_path / "d1", tmp_path / "d2"
    x1 = np.ones((4, 4), dtype=np.float32)
    x2 = np.full((4, 4), 2.0, dtype=np.float32)

    ckpt.save_local({"x": _cpu_tensor("x", x1)}, d1, step=1, rank=0)
    gen = ckpt.begin_upload(remote, step=1, ranks=[0])
    ckpt.upload_local(d1, remote, step=1, rank=0, generation=gen)
    ckpt.finalize_upload(remote, step=1, ranks=[0], generation=gen)

    ckpt.save_local({"x": _cpu_tensor("x", x2)}, d2, step=1, rank=0)
    with pytest.raises(FormatError, match="拒绝"):
        ckpt.upload_local(d2, remote, step=1, rank=0, generation=gen)
    # 失败后 d2 不得获得该 generation 标记
    assert not (d2 / "step_1" / "GENERATION").exists()


def test_p0_03_adjacent_shards_never_bypass_default_crc(tmp_path: Path) -> None:
    root = tmp_path / "ckpt"
    step_dir = root / "step_1"
    step_dir.mkdir(parents=True)

    part1 = np.ones((1024,), dtype=np.float32).tobytes()
    part2 = np.full((1024,), 2.0, dtype=np.float32).tobytes()
    data_path = step_dir / "__0_0.distcp"
    data_path.write_bytes(part1 + part2)

    c1_chunk, c1_vals = crc32c_chunks(memoryview(part1))
    c2_chunk, c2_vals = crc32c_chunks(memoryview(part2))
    idx = CheckpointIndex(
        tensors={
            "w": TensorMeta(
                global_shape=(2048,),
                dtype="f32",
                shards=(
                    ShardMeta(
                        file="__0_0.distcp",
                        byte_offset=0,
                        length=4096,
                        offsets=(0,),
                        shape=(1024,),
                        crc_chunk_bytes=c1_chunk,
                        crc32c_chunks=c1_vals,
                    ),
                    ShardMeta(
                        file="__0_0.distcp",
                        byte_offset=4096,
                        length=4096,
                        offsets=(1024,),
                        shape=(1024,),
                        crc_chunk_bytes=c2_chunk,
                        crc32c_chunks=c2_vals,
                    ),
                ),
            )
        },
        step=1,
    )
    ls = LocalStorage(root, direct_io=False)
    meta_bytes = ckpt.write_metadata(ls, 1, idx)
    ckpt.write_commit(
        ls,
        ckpt.CommitRecord.of_metadata(step=1, metadata=meta_bytes, files={"__0_0.distcp": 8192}),
    )

    # 正常读应全量校验通过
    ok = load_local(root, step=1, device="cpu", verify_crc=True)
    assert ok.unverified_bytes == 0
    assert ok.verified_blocks == 2

    # 篡改前 4 字节必须抛 ChecksumError，绝不能静默返回 0.0
    raw = bytearray(data_path.read_bytes())
    raw[0:4] = b"\x00\x00\x00\x00"
    data_path.write_bytes(bytes(raw))
    with pytest.raises(ChecksumError):
        load_local(root, step=1, device="cpu", verify_crc=True)


def test_p0_04_upload_rejects_corrupted_local_metadata(tmp_path: Path) -> None:
    local_root = tmp_path / "local"
    remote = LocalStorage(tmp_path / "remote", conditional_writes=True)
    ckpt.save_local({"x": _cpu_tensor("x", np.ones((4,), dtype=np.float32))}, local_root, step=1)

    meta_path = local_root / "step_1" / ".metadata"
    meta_path.write_text(meta_path.read_text(encoding="utf-8").replace('"x"', '"y"'), encoding="utf-8")

    gen = ckpt.begin_upload(remote, step=1, ranks=[0])
    with pytest.raises(ChecksumError):
        ckpt.upload_local(local_root, remote, step=1, rank=0, generation=gen)


def test_p0_05_promote_remote_tails_rejects_missing_data_and_preserves_old_gen(tmp_path: Path) -> None:
    remote = LocalStorage(tmp_path / "remote", conditional_writes=True)
    d1, d2 = tmp_path / "d1", tmp_path / "d2"
    x1 = np.ones((8,), dtype=np.float32)
    x2 = np.full((8,), 2.0, dtype=np.float32)

    ckpt.save_local({"x": _cpu_tensor("x", x1)}, d1, step=1, rank=0)
    gen1 = ckpt.begin_upload(remote, step=1, ranks=[0])
    ckpt.upload_local(d1, remote, step=1, rank=0, generation=gen1)
    ckpt.finalize_upload(remote, step=1, ranks=[0], generation=gen1)

    ckpt.save_local({"x": _cpu_tensor("x", x2)}, d2, step=1, rank=0)
    gen2 = ckpt.begin_upload(remote, step=1, ranks=[0])
    ckpt.upload_local(d2, remote, step=1, rank=0, generation=gen2)
    # 删除 gen2 的数据文件，只留 .metadata 和 L2 COMMIT
    remote.delete(data_key(1, 0, "__0_0.distcp", gen2))

    promoted = promote_remote_tails(remote)
    assert promoted == []
    restored = ckpt.load_object(remote, step=1, device="cpu")
    assert restored.generation == gen1.id
    np.testing.assert_array_equal(restored.tensors["x"].numpy(), x1)


def test_p0_06_next_seq_parses_full_step_prefixed_keys() -> None:
    keys = [
        "step_10/gen_0007-abcd1234/rank_0/COMMIT",
        "step_10/gen_0003-11112222/rank_0/.metadata",
    ]
    assert next_seq(keys, current=0, step=10) == 8
    assert next_seq(keys, current=0) == 8


def test_p0_07_gc_cas_prevents_deleting_concurrently_committed_step(tmp_path: Path) -> None:
    remote = LocalStorage(tmp_path / "remote", conditional_writes=True)
    local_root = tmp_path / "local"
    x6 = np.full((8,), 6.0, dtype=np.float32)
    x7 = np.full((8,), 7.0, dtype=np.float32)

    ckpt.save_local({"x": _cpu_tensor("x", x6)}, local_root, step=6, rank=0)
    gen6 = ckpt.begin_upload(remote, step=6, ranks=[0])
    ckpt.upload_local(local_root, remote, step=6, rank=0, generation=gen6)

    ckpt.save_local({"x": _cpu_tensor("x", x7)}, local_root, step=7, rank=0)
    gen7 = ckpt.begin_upload(remote, step=7, ranks=[0])
    ckpt.upload_local(local_root, remote, step=7, rank=0, generation=gen7)
    ckpt.finalize_upload(remote, step=7, ranks=[0], generation=gen7)

    # 在 GC 执行 put_if_match 之前并发提交 step 6（模拟竞态窗口）
    orig_put_if_match = remote.put_if_match
    injected = {"done": False}

    def racing_put_if_match(key: str, data: bytes, expected_etag: str):
        if key == "step_6/STATUS" and not injected["done"]:
            injected["done"] = True
            # 外部写者抢先完成 step 6 L3 提交
            ckpt.finalize_upload(remote, step=6, ranks=[0], generation=gen6, keep=None)
        return orig_put_if_match(key, data, expected_etag)

    remote.put_if_match = racing_put_if_match  # type: ignore[method-assign]
    collect(local_root, remote, rank=0, dry_run=False, keep_local=1)

    # step 6 刚提交的 L3 版本必须完好无损！
    restored = ckpt.load_object(remote, step=6, device="cpu")
    np.testing.assert_array_equal(restored.tensors["x"].numpy(), x6)


def test_p0_08_cross_rank_dtype_conflict_rejected() -> None:
    per_rank = {
        0: [ShardSource("w", (4,), "f32", Region((0,), (2,)))],
        1: [ShardSource("w", (4,), "i32", Region((2,), (2,)))],
    }
    with pytest.raises(PlanError, match="元数据冲突"):
        plan_ranks(per_rank)


def test_p0_09_duplicate_fqn_shards_in_single_rank_rejected(tmp_path: Path) -> None:
    arr = np.ones((4,), dtype=np.float32)
    sources = [
        ShardSource("w", (8,), "f32", Region((0,), (4,))),
        ShardSource("w", (8,), "f32", Region((4,), (4,))),
    ]
    with pytest.raises(PlanError, match="重复 FQN"):
        ckpt.save_local({"w": _cpu_tensor("w", arr)}, tmp_path / "ckpt", step=1, sources=sources)


def test_p0_10_gate_rejects_oversized_request_immediately() -> None:
    pool = PinnedBufferPool(chunk_bytes=4096, min_chunks=1, max_bytes=4096, timeout=None)
    mgr = SnapshotManager(pool, max_inflight=1)
    try:
        with pytest.raises(SnapshotError, match="超过 buffer 池上限"):
            mgr.trigger(step=1, nbytes=8192)
    finally:
        pool.close()


def test_p0_11_and_p0_13_native_closed_file_and_aligned_view_lifetime(tmp_path: Path) -> None:
    if not native.available():
        pytest.skip("ckpt_native not built")

    p = tmp_path / "data.bin"
    p.write_bytes(b"\x00" * 4096)
    f = native.LocalFile.open_read(str(p))
    f.close()
    with pytest.raises(ValueError, match="closed"):
        f.sync()

    # P0-13：销毁临时 AlignedView 后，单独存活的 view 仍持有底层 C++ buffer 所有权
    view = native.aligned_view(4096).view
    gc.collect()
    view[0] = 42
    view[-1] = 99
    assert view[0] == 42 and view[-1] == 99
    view.release()


def test_p1_01_gate_skipped_streak_never_diverges_across_ranks() -> None:
    links = dist.ThreadedCollective.linked(2)
    pools = [
        PinnedBufferPool(chunk_bytes=4096, min_chunks=1, max_bytes=4096, timeout=0)
        for _ in range(2)
    ]
    mgrs = [
        SnapshotManager(pools[r], max_inflight=1, force_after_skips=1, collective=links[r])
        for r in range(2)
    ]
    try:
        def run_step(step: int):
            res: list[Any] = [None, None]
            threads = [
                threading.Thread(
                    target=lambda i=r: res.__setitem__(i, mgrs[i].trigger(step, 4096))
                )
                for r in range(2)
            ]
            for t in threads:
                t.start()
            for t in threads:
                t.join()
            return res

        t1 = run_step(1)
        assert t1[0].decision is TriggerDecision.START and t1[1].decision is TriggerDecision.START
        t2 = run_step(2)
        assert t2[0].decision is TriggerDecision.SKIP and t2[1].decision is TriggerDecision.SKIP

        # 仅让 rank 0 提交完成，rank 1 仍在途
        t1[0].snapshot.d2h_done()
        t1[0].snapshot.persist_ok()
        t1[0].snapshot.commit_ok()

        t3 = run_step(3)
        assert t3[0].decision == t3[1].decision == TriggerDecision.FORCE_WAIT
    finally:
        for p in pools:
            p.close()


def test_p1_02_collective_timeout_poisons_round_for_late_rank() -> None:
    links = dist.ThreadedCollective.linked(2)
    with pytest.raises(dist.CollectiveError, match="超时"):
        links[0].all_reduce_max_int64([0], timeout=0.05)
    with pytest.raises(dist.CollectiveError, match="失效"):
        links[1].all_reduce_max_int64([0], timeout=0.05)


def test_p1_04_renamed_step_dir_and_corrupt_utf8_commit_raise_format_error(tmp_path: Path) -> None:
    root = tmp_path / "ckpt"
    ckpt.save_local({"x": _cpu_tensor("x", np.ones((4,), dtype=np.float32))}, root, step=8)
    shutil.move(str(root / "step_8"), str(root / "step_88"))

    with pytest.raises(FormatError):
        load_local(root, step=88, device="cpu")

    # 损坏 COMMIT 为非法 UTF-8 字节必须报 FormatError（而非原始 UnicodeDecodeError）
    (root / "step_88" / "COMMIT").write_bytes(b"\x80\xa0\xff")
    with pytest.raises(FormatError):
        read_commit(LocalStorage(root, direct_io=False), 88)


def test_p1_08_mpu_cleanup_never_aborts_other_run_keys() -> None:
    aborted: list[tuple[str, str]] = []

    class FakeS3:
        supports_conditional_writes = True

        def list_multipart_uploads(self, _prefix: str):
            return [
                SimpleNamespace(
                    key="run_b/step_5/gen_0001-abcd/rank_0/file",
                    upload_id="u1",
                    initiated=datetime.now(UTC) - timedelta(hours=3),
                )
            ]

        def abort_multipart_upload(self, key: str, upload_id: str):
            aborted.append((key, upload_id))

    res = ckpt.cleanup_stale_multipart_uploads(FakeS3(), dry_run=False)
    assert res == ()
    assert aborted == []


def test_p1_12_recv_msg_timeout_does_not_leak_scm_rights_fd() -> None:
    s1, s2 = socket.socketpair(socket.AF_UNIX, socket.SOCK_STREAM)
    mfd = os.memfd_create("p1_12_test")
    try:
        before_fds = len(os.listdir(f"/proc/{os.getpid()}/fd"))
        socket.send_fds(s1, [b"\x00"], [mfd])  # 只发 1 字节 header + 1 个 fd
        s2.settimeout(0.05)
        with pytest.raises(socket.timeout):
            recv_msg(s2)
        after_fds = len(os.listdir(f"/proc/{os.getpid()}/fd"))
        assert after_fds == before_fds
    finally:
        os.close(mfd)
        s1.close()
        s2.close()


def test_p2_01_dtensor_non_divisible_matches_torch_chunk() -> None:
    class Shard:
        def __init__(self, dim: int) -> None:
            self.dim = dim

    class FakeMesh:
        def __init__(self, shape: tuple[int, ...], coord: tuple[int, ...]) -> None:
            self.shape = shape
            self._coord = coord

        def get_coordinate(self) -> tuple[int, ...]:
            return self._coord

    class FakeDTensor:
        def __init__(self, global_shape, local_arr, mesh, placements) -> None:
            self.shape = global_shape
            self.dtype = local_arr.dtype
            self.device_mesh = mesh
            self.placements = placements
            self._local = local_arr

        def to_local(self):
            return self._local

    # 10 / 4 -> PyTorch torch.chunk 语义是 (3, 3, 3, 1)，而非 (3, 3, 2, 2)
    expected = [(0, 3), (3, 3), (6, 3), (9, 1)]
    for rank, (off, size) in enumerate(expected):
        dt = FakeDTensor((10,), np.zeros((size,), dtype=np.float32), FakeMesh((4,), (rank,)), (Shard(0),))
        sh = describe("w", dt)
        assert sh.region == Region((off,), (size,))
