"""GC 执行器、后台线程与代际竞争，使用真实本地文件或 S3 测试服务。"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import sim
from ckpt_helpers import cpu_tensor, wait_until

import api as ckpt
from commit.gc import (
    COMMITTED,
    LOCAL,
    NOT_UPLOADED,
    REMOTE,
    REMOTE_READ_ONLY,
    SUPERSEDED,
    UPLOADED,
    GcWorker,
    collect,
)
from commit.local import version_key
from storage.base import StorageBackend, StorageError
from storage.local import LocalStorage

DEVICE = "cuda:0"


# --- 执行器 ---------------------------------------------------------------


class _BrokenRemote(StorageBackend):
    """远端整体不可达：任何操作都抛 ``StorageError``。"""

    def write(self, key: str, data: bytes) -> None:
        raise StorageError("remote is down")

    def read(self, key: str) -> bytes:
        raise StorageError("remote is down")

    def read_range(self, key: str, offset: int, length: int) -> bytes:
        raise StorageError("remote is down")

    def rename_or_put(self, src: str, dst: str) -> None:
        raise StorageError("remote is down")

    def list(self, prefix: str = "") -> list[str]:
        raise StorageError("remote is down")

    def delete(self, key: str) -> None:
        raise StorageError("remote is down")


def _save(state, local, step: int) -> None:
    ckpt.save_local(sim.to_device(state.step_once(), device=DEVICE), local, step=step)


def _upload(local, remote, step: int, rank: int = 0) -> None:
    ckpt.upload_local(local, remote, step=step, rank=rank)


def _finalize(remote, step: int, ranks=(0,), *, reclaim_stale: bool = True) -> None:
    ckpt.finalize_upload(
        remote,
        step=step,
        ranks=list(ranks),
        layout={"tp": 1},
        reclaim_stale=reclaim_stale,
    )


def test_dry_run_only_plans_then_real_run_deletes(state, tmp_path) -> None:
    """``dry_run`` 只给计划；真跑之后本地目录消失，远端分片提交点不动。"""
    local = tmp_path / "local"
    remote_root = tmp_path / "remote"
    remote = LocalStorage(remote_root, conditional_writes=True)

    _save(state, local, 1)
    _upload(local, remote, 1)
    _finalize(remote, 1)

    plan_only = collect(local, remote, rank=0, dry_run=True, keep_local=0)
    assert plan_only.steps_for(LOCAL) == ()
    assert plan_only.planned[0].location == LOCAL
    assert plan_only.planned[0].reason == UPLOADED
    assert (local / version_key(1)).is_dir(), "dry_run 不能动文件"

    report = collect(local, remote, rank=0, dry_run=False, keep_local=0)
    assert report.steps_for(LOCAL) == (1,)
    assert report.reclaimed_bytes > 0
    assert not (local / version_key(1)).exists()
    assert (remote_root / version_key(1) / "STATUS").is_file(), "远端已提交版本永不删"


def test_upload_incomplete_keeps_local(state, tmp_path) -> None:
    """没上传完（远端没有本 rank 的分片提交点）：本地是唯一副本，必须留着。"""
    local = tmp_path / "local"
    remote = LocalStorage(tmp_path / "remote", conditional_writes=True)

    _save(state, local, 1)

    report = collect(local, remote, rank=0, dry_run=False)

    assert report.deleted == ()
    assert report.skipped == ((LOCAL, 1, NOT_UPLOADED),)
    assert (local / version_key(1) / "COMMIT").is_file()


def test_other_rank_upload_does_not_release_this_one(state, tmp_path) -> None:
    """远端有 rank 1 的分片提交点，不代表本 rank（0）那份传完了。"""
    local = tmp_path / "local"
    remote = LocalStorage(tmp_path / "remote", conditional_writes=True)

    _save(state, local, 1)
    _upload(local, remote, 1, rank=1)

    report = collect(local, remote, rank=0, dry_run=False)

    assert report.deleted == ()
    assert (local / version_key(1)).is_dir()


def test_superseded_version_is_reclaimed_on_disk(state, tmp_path) -> None:
    """第 1 代没传成功、第 2 代已经提交：本地 1 是确定的残片。"""
    local = tmp_path / "local"
    remote = LocalStorage(tmp_path / "remote", conditional_writes=True)

    _save(state, local, 1)          # 假设上传失败 / 被放弃
    _save(state, local, 2)
    _upload(local, remote, 2)
    _finalize(remote, 2)

    report = collect(local, remote, rank=0, dry_run=False, keep_local=0)

    assert sorted(report.steps_for(LOCAL)) == [1, 2]
    assert {item.step: item.reason for item in report.deleted} == {
        1: SUPERSEDED,
        2: UPLOADED,
    }
    assert list(local.glob("step_*")) == []


def test_recovery_copy_stays_local_and_is_reused(state, tmp_path) -> None:
    """默认窗口下：最新的已提交版本留在本地，回退时零下载直接读。"""
    local = tmp_path / "local"
    remote = LocalStorage(tmp_path / "remote", conditional_writes=True)

    _save(state, local, 1)
    _upload(local, remote, 1)
    _finalize(remote, 1)
    _save(state, local, 2)
    _upload(local, remote, 2)
    _finalize(remote, 2)

    report = collect(local, remote, rank=0, dry_run=False)

    assert report.recovery_steps() == (2,)
    assert report.steps_for(LOCAL) == (1,)
    assert (local / version_key(2)).is_dir(), "最新一代留在本地当热副本"
    assert not (local / version_key(1)).exists(), "更旧的一代照旧回收"

    reused = ckpt.load_checkpoint(remote, local_root=local, step=2, device=DEVICE)
    assert reused.source == "local"
    assert reused.download_bytes == 0


def test_remote_unreachable_deletes_nothing(state, tmp_path) -> None:
    """远端不可达：「查不到」不能当成「可以删」，本地一个都不动。"""
    local = tmp_path / "local"

    _save(state, local, 1)

    report = collect(local, _BrokenRemote(), rank=0, dry_run=False)

    assert report.aborted is not None and "unreachable" in report.aborted
    assert report.deleted == ()
    assert (local / version_key(1)).is_dir()


def test_crash_residue_is_cleaned_once_superseded(state, tmp_path) -> None:
    """崩溃留下的无 COMMIT 残目录：等有更新的一代提交后自动回收。"""
    local = tmp_path / "local"
    remote = LocalStorage(tmp_path / "remote", conditional_writes=True)

    residue = local / version_key(1)
    residue.mkdir(parents=True)
    (residue / "__0_0.distcp").write_bytes(b"x" * 4096)

    _save(state, local, 2)
    _upload(local, remote, 2)
    _finalize(remote, 2)

    report = collect(local, remote, rank=0, dry_run=False)

    assert 1 in report.steps_for(LOCAL)
    assert not residue.exists()


def test_gc_is_idempotent_after_interrupt(state, tmp_path) -> None:
    """删到一半被打断（只剩数据文件、提交点已没）：重跑收敛且不抛错。"""
    local = tmp_path / "local"
    remote_root = tmp_path / "remote"
    remote = LocalStorage(remote_root, conditional_writes=True)

    _save(state, local, 1)
    _upload(local, remote, 1)
    _finalize(remote, 1)
    _save(state, local, 2)
    _upload(local, remote, 2)
    _finalize(remote, 2)

    # 打断的现场：本地 step 1 的 COMMIT 已删，数据还在
    (local / version_key(1) / "COMMIT").unlink()
    assert (local / version_key(1) / "__0_0.distcp").is_file()

    first = collect(local, remote, rank=0, dry_run=False)
    second = collect(local, remote, rank=0, dry_run=False)

    assert first.steps_for(LOCAL) == (1,), "被打断的 1 收敛掉，2 留在恢复层"
    assert first.recovery_steps() == (2,)
    assert second.deleted == (), "第二次没有东西可删"
    assert [p.name for p in local.glob("step_*")] == [version_key(2)]


def test_stale_remote_prefix_is_reclaimed_on_disk(state, tmp_path) -> None:
    """远端半途的上传前缀（没有版本提交点）+ 有更新的一代 ⇒ 整个前缀删掉。"""
    local = tmp_path / "local"
    remote_root = tmp_path / "remote"
    remote = LocalStorage(remote_root, conditional_writes=True)

    stale = remote_root / version_key(1) / "rank_0"
    stale.mkdir(parents=True)
    (stale / "__0_0.distcp").write_bytes(b"x" * 4096)

    _save(state, local, 2)
    _upload(local, remote, 2)
    _finalize(remote, 2)

    report = collect(local, remote, rank=0, dry_run=False)

    assert report.steps_for(REMOTE) == (1,)
    assert not (remote_root / version_key(1)).exists()
    assert (remote_root / version_key(2) / "STATUS").is_file()


# --- 周期线程 -------------------------------------------------------------


def test_worker_cleans_on_start_and_stops(state, tmp_path) -> None:
    """启动时立刻跑一次（回收上次运行崩溃的残目录），之后按周期跑。"""
    local = tmp_path / "local"
    remote = LocalStorage(tmp_path / "remote", conditional_writes=True)

    _save(state, local, 1)
    _upload(local, remote, 1)
    _finalize(remote, 1)

    worker = GcWorker(local, remote, rank=0, interval=0.05, dry_run=False, keep_local=0)
    with worker:
        assert wait_until(lambda: not (local / version_key(1)).exists(), timeout=2, interval=0.01), "启动那一次就该清掉"

    assert worker.reports and worker.reports[0].steps_for(LOCAL) == (1,)
    assert not worker.running


def test_worker_keeps_the_recovery_copy_by_default(state, tmp_path) -> None:
    """周期线程默认按恢复层窗口跑：最新已提交版本留在本地。"""
    local = tmp_path / "local"
    remote = LocalStorage(tmp_path / "remote", conditional_writes=True)

    _save(state, local, 1)
    _upload(local, remote, 1)
    _finalize(remote, 1)

    worker = GcWorker(local, remote, rank=0, interval=60.0, dry_run=False)
    report = worker.run_once()

    assert report.recovery_steps() == (1,)
    assert (local / version_key(1)).is_dir()


def test_worker_keeps_running_when_remote_is_down(state, tmp_path) -> None:
    """远端不可达：每次都是空操作（``aborted``），线程不退出、不误删。"""
    local = tmp_path / "local"
    _save(state, local, 1)

    worker = GcWorker(local, _BrokenRemote(), rank=0, interval=0.02, dry_run=False)
    with worker:
        assert wait_until(lambda: len(worker.reports) >= 2, timeout=2, interval=0.01), "不可达也要继续按周期跑"

    assert all(report.aborted for report in worker.reports)
    assert all(report.deleted == () for report in worker.reports)
    assert (local / version_key(1)).is_dir(), "远端不可达时本地一个都不删"


# --- 代际残片（stale generation） ------------------------------------------


def _upload_generation(local, remote, step: int, generation) -> None:
    ckpt.upload_local(local, remote, step=step, rank=0, generation=generation)


def test_collect_deletes_stale_generation_and_keeps_current(state, tmp_path) -> None:
    local = tmp_path / "local"
    remote = LocalStorage(tmp_path / "remote", conditional_writes=True)
    _save(state, local, 5)

    stale = ckpt.begin_upload(remote, step=5, ranks=[0])
    _upload_generation(local, remote, 5, stale)
    current = ckpt.begin_upload(remote, step=5, ranks=[0])
    _upload_generation(local, remote, 5, current)
    _finalize(remote, 5, reclaim_stale=False)  # 旧代留给 collect 收

    report = collect(local, remote, rank=0, dry_run=False)

    assert [
        item.generation for item in report.deleted if item.location == REMOTE
    ] == [stale.id]
    assert remote.list(f"step_5/{stale.id}") == [], "旧代整段删掉"
    assert remote.list(f"step_5/{current.id}"), "当前代不动"
    assert report.recovery_steps() == (5,), "本 rank 已上传，本地留作恢复层"
    assert (local / version_key(5)).is_dir()


def test_uncommitted_status_alone_never_makes_a_version_visible(tmp_path) -> None:
    """只写了未提交的 STATUS（committed=null）、没写数据：既不是版本，也不删 STATUS。"""
    remote = LocalStorage(tmp_path / "remote", conditional_writes=True)
    generation = ckpt.begin_upload(remote, step=7, ranks=[0])

    report = collect(tmp_path / "local", remote, rank=0, dry_run=False)

    assert 7 not in report.versions
    assert report.steps_for(REMOTE) == ()
    assert remote.list(f"step_7/{generation.id}") == []
    assert remote.list("step_7/STATUS"), "STATUS 本身不是数据，留着让下次重试知道序号"


def test_stale_generation_delete_order_is_rank_commit_then_data(state, tmp_path, monkeypatch) -> None:
    """单代删除：先删 L2，再删数据 —— 不会留下「看着像传完了」的前缀。"""
    local = tmp_path / "local"
    remote = LocalStorage(tmp_path / "remote", conditional_writes=True)
    _save(state, local, 5)
    stale = ckpt.begin_upload(remote, step=5, ranks=[0])
    _upload_generation(local, remote, 5, stale)
    current = ckpt.begin_upload(remote, step=5, ranks=[0])
    _upload_generation(local, remote, 5, current)
    _finalize(remote, 5, reclaim_stale=False)  # 旧代留给 collect 收

    deleted: list[str] = []
    real_delete = remote.delete
    def record_delete(key):
        deleted.append(key)
        return real_delete(key)

    monkeypatch.setattr(remote, "delete", record_delete)

    collect(local, remote, rank=0, dry_run=False)

    old = [key for key in deleted if key.startswith(f"step_5/{stale.id}/")]
    rank_commit = f"step_5/{stale.id}/rank_0/COMMIT"
    data = next(key for key in old if key.endswith(".distcp"))
    assert old[0] == rank_commit
    assert old.index(rank_commit) < old.index(data)


def test_read_only_remote_is_listed_but_never_deleted(state, tmp_path, make_storage) -> None:
    """只读端点：远端候选一律跳过（``remote_read_only``），一个对象都不删。"""
    writer = make_storage()
    root = tmp_path / "local-2"
    _save(state.step_once(), root, 2)
    generation = ckpt.begin_upload(writer, step=2, ranks=[0])
    ckpt.upload_local(root, writer, step=2, rank=0, generation=generation)
    ckpt.finalize_upload(writer, step=2, ranks=[0], generation=generation, keep=None)
    writer.write("step_1/rank_0/junk.bin", b"stale residue")

    reader = make_storage(conditional_writes="off")
    report = collect(root, reader, rank=0, dry_run=False)

    assert not [item for item in report.deleted if item.location == REMOTE]
    assert (REMOTE, 1, REMOTE_READ_ONLY) in report.skipped
    assert (REMOTE, 2, COMMITTED) in report.skipped


# --- 当前代看 GEN，不看落后的 L3 -----------------------------------------


def test_in_flight_generation_is_kept_when_the_commit_lags(state, tmp_path) -> None:
    """L3 仍指向旧代、新一代正在传：两代都不是残片。

    L3 只在提交成功时才写，所以「已 acquire 但还没提交」的那一代，拿 L3 当当前代
    就会被整段删掉 —— 写者随后 ``finalize_upload`` 只会拿到「对象缺失」，白传一遍；
    GC 周期短于重传耗时时还会活锁。本地那一条对应 ``test_local_copy_...`` 用例。
    """
    local = tmp_path / "local"
    remote = LocalStorage(tmp_path / "remote", conditional_writes=True)
    _save(state, local, 5)
    gen1 = ckpt.begin_upload(remote, step=5, ranks=[0])
    _upload_generation(local, remote, 5, gen1)
    _finalize(remote, 5)

    ckpt.delete_local_version(local, 5)
    _save(state, local, 5)  # 同 step 重存：清旧目录后写入新数据
    gen2 = ckpt.begin_upload(remote, step=5, ranks=[0])
    _upload_generation(local, remote, 5, gen2)  # 传完但还没提交 L3

    report = collect(local, remote, rank=0, dry_run=False, keep_local=0)

    assert not [item for item in report.deleted if item.location == REMOTE]
    assert remote.list(f"step_5/{gen2.id}"), "在传的那一代不能被删"
    assert remote.list(f"step_5/{gen1.id}"), "已提交的那一代更不能删"
    assert report.steps_for(LOCAL) == (5,), "最新代已上传，本地是冗余"

    # 提交之后它才成为「旧代」，这时才该回收
    _finalize(remote, 5, reclaim_stale=False)
    report = collect(local, remote, rank=0, dry_run=False, keep_local=0)
    assert [
        item.generation for item in report.deleted if item.location == REMOTE
    ] == [gen1.id]
    assert remote.list(f"step_5/{gen1.id}") == []
    assert remote.list(f"step_5/{gen2.id}"), "当前代不动"


def test_local_copy_of_the_new_attempt_is_not_treated_as_uploaded(
    state, tmp_path
) -> None:
    """本 rank 在**旧代**传过，不代表刚写好的新数据已上传：本地留着。"""
    local = tmp_path / "local"
    remote = LocalStorage(tmp_path / "remote", conditional_writes=True)
    _save(state, local, 5)
    gen1 = ckpt.begin_upload(remote, step=5, ranks=[0])
    _upload_generation(local, remote, 5, gen1)
    _finalize(remote, 5)

    ckpt.delete_local_version(local, 5)
    _save(state, local, 5)  # 重存：本地目录换成新数据，还没上传
    gen2 = ckpt.begin_upload(remote, step=5, ranks=[0])

    report = collect(local, remote, rank=0, dry_run=False, keep_local=0)

    assert (local / version_key(5)).is_dir(), "新数据还没传，本地是唯一副本"
    assert (LOCAL, 5, NOT_UPLOADED) in report.skipped
    assert not report.deleted, "旧代的 L2 不能证明这一代传完了"
    assert remote.list(f"step_5/{gen1.id}"), f"{gen2.id} 还没提交，旧代仍在服务恢复"


def test_missing_status_falls_back_to_the_newest_directory(state, tmp_path) -> None:
    """STATUS 被外部删掉：判据降级为「目录里序号最大的那一代」，正在传的那一代受保护。"""
    local = tmp_path / "local"
    remote = LocalStorage(tmp_path / "remote", conditional_writes=True)
    _save(state, local, 5)
    gen1 = ckpt.begin_upload(remote, step=5, ranks=[0])
    _upload_generation(local, remote, 5, gen1)
    _finalize(remote, 5)
    ckpt.delete_local_version(local, 5)
    _save(state, local, 5)
    gen2 = ckpt.begin_upload(remote, step=5, ranks=[0])
    _upload_generation(local, remote, 5, gen2)
    remote.delete("step_5/STATUS")

    report = collect(local, remote, rank=0, dry_run=False, keep_local=0)

    assert [
        item.generation for item in report.deleted if item.location == REMOTE
    ] == [gen1.id]
    assert remote.list(f"step_5/{gen2.id}"), "序号最大的代受保护"


def test_corrupted_status_keeps_everything(state, tmp_path) -> None:
    """STATUS 坏 JSON（读不出来）：进入 unknown_versions，一个代都不删。"""
    local = tmp_path / "local"
    remote = LocalStorage(tmp_path / "remote", conditional_writes=True)
    _save(state, local, 5)
    gen1 = ckpt.begin_upload(remote, step=5, ranks=[0])
    _upload_generation(local, remote, 5, gen1)
    _finalize(remote, 5)
    ckpt.delete_local_version(local, 5)
    _save(state, local, 5)
    gen2 = ckpt.begin_upload(remote, step=5, ranks=[0])
    _upload_generation(local, remote, 5, gen2)
    remote.write("step_5/STATUS", b"{corrupted")

    report = collect(local, remote, rank=0, dry_run=False, keep_local=0)

    assert not [item for item in report.deleted if item.location == REMOTE]
    assert remote.list(f"step_5/{gen1.id}")
    assert remote.list(f"step_5/{gen2.id}")


def test_fenced_generation_is_reclaimed_once_the_next_one_lands(state, tmp_path) -> None:
    """GEN 已经推进到下一代：被 fence 的中间代才是确定的残片。"""
    local = tmp_path / "local"
    remote = LocalStorage(tmp_path / "remote", conditional_writes=True)
    _save(state, local, 5)
    gen1 = ckpt.begin_upload(remote, step=5, ranks=[0])
    _upload_generation(local, remote, 5, gen1)
    _finalize(remote, 5, reclaim_stale=False)

    fenced = ckpt.begin_upload(remote, step=5, ranks=[0])
    _upload_generation(local, remote, 5, fenced)  # 传完但被下一次 acquire 顶掉
    current = ckpt.begin_upload(remote, step=5, ranks=[0])
    _upload_generation(local, remote, 5, current)
    _finalize(remote, 5, reclaim_stale=False)  # L3 跟到 gen3，前两代才是残片

    report = collect(local, remote, rank=0, dry_run=False, keep_local=0)

    assert [
        item.generation for item in report.deleted if item.location == REMOTE
    ] == [gen1.id, fenced.id]
    assert remote.list(f"step_5/{gen1.id}") == []
    assert remote.list(f"step_5/{fenced.id}") == []
    assert remote.list(f"step_5/{current.id}"), "最新一次尝试不动"


def test_finalize_reclaims_the_previous_generation(state, tmp_path) -> None:
    """提交成功就顺手收掉同 step 旧代，不必等周期 collect()。"""
    local = tmp_path / "local"
    remote = LocalStorage(tmp_path / "remote", conditional_writes=True)
    _save(state, local, 5)
    gen1 = ckpt.begin_upload(remote, step=5, ranks=[0])
    _upload_generation(local, remote, 5, gen1)

    ckpt.delete_local_version(local, 5)
    _save(state, local, 5)
    gen2 = ckpt.begin_upload(remote, step=5, ranks=[0])
    _upload_generation(local, remote, 5, gen2)
    _finalize(remote, 5)  # 默认 reclaim_stale=True

    assert remote.list(f"step_5/{gen1.id}") == [], "旧代已收，不需要 collect"
    assert remote.list(f"step_5/{gen2.id}")


def test_finalize_reclaim_never_touches_a_newer_generation(state, tmp_path) -> None:
    """收尾只删序号严格更小的代：更新的一代可能已经在传。"""
    local = tmp_path / "local"
    remote = LocalStorage(tmp_path / "remote", conditional_writes=True)
    _save(state, local, 5)
    gen1 = ckpt.begin_upload(remote, step=5, ranks=[0])
    _upload_generation(local, remote, 5, gen1)
    gen2 = ckpt.begin_upload(remote, step=5, ranks=[0])
    _upload_generation(local, remote, 5, gen2)
    gen3 = ckpt.begin_upload(remote, step=5, ranks=[0])
    _upload_generation(local, remote, 5, gen3)

    ckpt.reclaim_stale_generations(remote, 5, keep=gen2.id)

    assert remote.list(f"step_5/{gen1.id}") == []
    assert remote.list(f"step_5/{gen2.id}")
    assert remote.list(f"step_5/{gen3.id}"), "更新的一代绝不能被当成残片"


def test_finalize_succeeds_even_when_reclaim_fails(state, tmp_path, monkeypatch) -> None:
    """收尾删除失败不回滚提交：版本 COMMIT 已经写完，这一版就是可恢复的。"""
    import storage.upload as upload_mod

    local = tmp_path / "local"
    remote = LocalStorage(tmp_path / "remote", conditional_writes=True)
    _save(state, local, 5)
    gen1 = ckpt.begin_upload(remote, step=5, ranks=[0])
    _upload_generation(local, remote, 5, gen1)

    ckpt.delete_local_version(local, 5)
    _save(state, local, 5)
    gen2 = ckpt.begin_upload(remote, step=5, ranks=[0])
    _upload_generation(local, remote, 5, gen2)

    def boom(*args, **kwargs):
        raise StorageError("remote flaked during reclaim")

    monkeypatch.setattr(upload_mod, "reclaim_stale_generations", boom)

    commit = ckpt.finalize_upload(
        remote, step=5, ranks=[0], generation=gen2, keep=None
    )

    assert commit.generation == gen2.id
    assert remote.list(f"step_5/{gen2.id}"), "提交的这一代完好"
    assert remote.list(f"step_5/{gen1.id}"), "删失败只留下残片，下次 collect 收敛"

    monkeypatch.undo()
    report = collect(local, remote, rank=0, dry_run=False, keep_local=0)
    assert [
        item.generation for item in report.deleted if item.location == REMOTE
    ] == [gen1.id]


def test_gc_cas_prevents_deleting_concurrently_committed_step(tmp_path: Path, monkeypatch) -> None:
    remote = LocalStorage(tmp_path / "remote", conditional_writes=True)
    local_root = tmp_path / "local"
    x6 = np.full((8,), 6.0, dtype=np.float32)
    x7 = np.full((8,), 7.0, dtype=np.float32)

    ckpt.save_local({"x": cpu_tensor("x", x6)}, local_root, step=6, rank=0)
    gen6 = ckpt.begin_upload(remote, step=6, ranks=[0])
    ckpt.upload_local(local_root, remote, step=6, rank=0, generation=gen6)

    ckpt.save_local({"x": cpu_tensor("x", x7)}, local_root, step=7, rank=0)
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

    monkeypatch.setattr(remote, "put_if_match", racing_put_if_match)
    collect(local_root, remote, rank=0, dry_run=False, keep_local=1)

    assert injected["done"]
    # step 6 刚提交的 L3 版本必须完好无损！
    restored = ckpt.load_object(remote, step=6, device="cpu")
    np.testing.assert_array_equal(restored.tensors["x"].numpy(), x6)
