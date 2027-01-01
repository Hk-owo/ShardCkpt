"""S5 真多进程异步三层分离混沌注入、尾巴提升与长跑资源零泄漏审计。"""

from __future__ import annotations

import multiprocessing as mp
import os
import signal
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from pathlib import Path
from typing import Any

import numpy as np
import s3_stub

import api as ckpt
from async_ import Tensor, default_pool, get_backend
from audit.framework import AuditContext, ResourceSnapshot
from core.metadata import Device
from core.region import split
from planner.save_plan import ShardSource
from saver.comm import ROLE_TRAINER, NodeComm
from saver.config import SaverConfig
from storage.object import S3Config, S3Storage


def _to_cpu_tensor(name: str, arr: np.ndarray, dtype_str: str = "f32") -> Tensor:
    spec = Device.parse("cpu")
    backend = get_backend(spec)
    raw = np.ascontiguousarray(arr).tobytes()
    buf = backend.allocate(len(raw))
    backend.copy_h2d(buf, memoryview(raw))
    return Tensor(
        name=name,
        buffer=buf,
        device=spec,
        dtype=dtype_str,
        shape=tuple(int(d) for d in arr.shape),
        backend=backend,
    )


def _sigkill_before_commit_worker(
    rank: int,
    tp: int,
    local_root: str,
    step: int,
    seed: int,
) -> None:
    """在写出本地 COMMIT 的瞬间自杀 SIGKILL，制造真实半成品目录。"""
    import commit.local as commit_local
    import storage.local as storage_local

    def _kill(*_args: Any, **_kwargs: Any) -> None:
        os.kill(os.getpid(), signal.SIGKILL)

    # 覆盖 api.py 持有的 write_commit 引用
    ckpt.write_commit = _kill  # type: ignore[assignment]
    commit_local.write_commit = _kill  # type: ignore[assignment]
    _ = storage_local

    rng = np.random.default_rng(seed + step)
    arr = rng.standard_normal((64, 64)).astype(np.float32)
    reg = split(arr.shape, 1, rank, tp)
    piece = np.ascontiguousarray(arr[reg.slices])
    srcs = [ShardSource(fqn="w", global_shape=arr.shape, dtype="f32", region=reg)]
    ckpt.save_local(
        {"w": _to_cpu_tensor("w", piece)},
        Path(local_root),
        step=step,
        sources=srcs,
        rank=rank,
        layout={"tp": tp},
    )


def run(ctx: AuditContext) -> None:
    ctx.console.print("\n[bold cyan]=== S5: 异步多进程混沌 / 尾巴提升 / 长跑资源零泄漏审计 ===[/]")

    def check_tail_promotion_and_sigkill_isolation(case_dir: Path) -> dict[str, Any]:
        tp = 2
        rng = np.random.default_rng(ctx.seed + 50)
        state_s1 = rng.standard_normal((64, 64)).astype(np.float32)
        state_s2 = rng.standard_normal((64, 64)).astype(np.float32)

        with s3_stub.start() as srv:
            storage = S3Storage(
                S3Config(
                    bucket="ckpt",
                    prefix="chaos_tail",
                    endpoint_url=srv.endpoint_url,
                    access_key_id="k",
                    secret_access_key="s",
                )
            )
            try:
                # 1) 正常提交 step 1
                gen1 = ckpt.begin_upload(storage, step=1, ranks=[0, 1])
                for r in range(tp):
                    reg = split(state_s1.shape, 1, r, tp)
                    piece = np.ascontiguousarray(state_s1[reg.slices])
                    r_root = case_dir / f"r{r}"
                    ckpt.save_local(
                        {"w": _to_cpu_tensor("w", piece)},
                        r_root,
                        step=1,
                        sources=[ShardSource(fqn="w", global_shape=state_s1.shape, dtype="f32", region=reg)],
                        rank=r,
                        layout={"tp": tp},
                    )
                    ckpt.upload_local(r_root, storage, step=1, rank=r, generation=gen1)
                ckpt.finalize_upload(storage, step=1, ranks=[0, 1], generation=gen1, layout={"tp": tp})

                # 2) step 2：全员 L2 上传完成，但模拟 rank 0 在 L3 STATUS CAS 前崩溃（不调 finalize）
                gen2 = ckpt.begin_upload(storage, step=2, ranks=[0, 1])
                for r in range(tp):
                    reg = split(state_s2.shape, 1, r, tp)
                    piece = np.ascontiguousarray(state_s2[reg.slices])
                    r_root = case_dir / f"r{r}"
                    ckpt.save_local(
                        {"w": _to_cpu_tensor("w", piece)},
                        r_root,
                        step=2,
                        sources=[ShardSource(fqn="w", global_shape=state_s2.shape, dtype="f32", region=reg)],
                        rank=r,
                        layout={"tp": tp},
                    )
                    ckpt.upload_local(r_root, storage, step=2, rank=r, generation=gen2)

                # 默认 promote_tails=False 只能看到 step 1
                before_prom = ckpt.load_object(storage, step=None, device="cpu", promote_tails=False)
                assert before_prom.step == 1
                assert before_prom.tensors["w"].numpy().tobytes() == state_s1.tobytes()

                # 开启 promote_tails=True：合法将全员 L2 齐备的 step 2 提升为 L3 并完整恢复
                after_prom = ckpt.load_object(storage, step=None, device="cpu", promote_tails=True)
                assert after_prom.step == 2
                assert after_prom.tensors["w"].numpy().tobytes() == state_s2.tobytes()

                # 3) step 3：rank 1 在写本地 COMMIT 前被真实 SIGKILL 杀掉 -> 本地与远端均不可见 step 3
                mp_ctx = mp.get_context("spawn")
                p = mp_ctx.Process(
                    target=_sigkill_before_commit_worker,
                    args=(1, tp, str(case_dir / "r1"), 3, ctx.seed),
                )
                try:
                    p.start()
                    p.join(timeout=15.0)
                    assert p.exitcode == -signal.SIGKILL, f"预期 SIGKILL(-9)，实际 {p.exitcode}"
                finally:
                    if p.is_alive():
                        p.kill()
                    if p.pid is not None:
                        p.join()
                    p.close()
                assert not (case_dir / "r1" / "step_3" / "COMMIT").exists()

                still_s2 = ckpt.load_object(storage, step=None, device="cpu", promote_tails=True)
                assert still_s2.step == 2
                assert still_s2.tensors["w"].numpy().tobytes() == state_s2.tobytes()
                return {
                    "detail": "全员 L2 尾巴合法提升(step 2) + 真 SIGKILL 半成品零污染(step 3 不可见) 验证通过"
                }
            finally:
                storage.close()

    ctx.run_check(
        stage="S5",
        name="L2 尾巴提升 (promote_remote_tails) & 真 SIGKILL 半成品隔离",
        adrs=("ADR-0001", "ADR-0010"),
        fn=check_tail_promotion_and_sigkill_isolation,
    )

    def check_async_long_run_and_resource_leak(case_dir: Path) -> dict[str, Any]:
        tp = 2
        total_steps = 10 if ctx.profile == "fast" else 20
        keep_versions = 3
        keep_local = 1
        run_id = "run_0001"

        snap_before = ResourceSnapshot.capture()
        rng = np.random.default_rng(ctx.seed + 51)
        base_w = rng.standard_normal((128, 128)).astype(np.float32)
        base_b = rng.standard_normal((128,)).astype(np.float32)
        last_w = base_w
        last_b = base_b

        with s3_stub.start() as srv, NodeComm(world_size=tp, base_dir=case_dir / "comm") as comm:
            s3_cfg = S3Config(
                bucket="ckpt",
                prefix="leak_audit",
                endpoint_url=srv.endpoint_url,
                access_key_id="k",
                secret_access_key="s",
            )
            max_inflight = 2
            with ExitStack() as cleanup:
                savers = []
                for r in range(tp):
                    saver = ckpt.AsyncSaver(
                        SaverConfig(
                            local_root=case_dir / f"r{r}",
                            remote_config=s3_cfg,
                            run_id=run_id,
                            rank=r,
                            ranks=(0, 1),
                            max_inflight=max_inflight,
                            keep_versions=keep_versions,
                            keep_local=keep_local,
                            shutdown_timeout=25.0,
                        ),
                        comm=comm.client(r, role=ROLE_TRAINER),
                        world_size=tp,
                    )
                    cleanup.callback(saver.close, timeout=25.0)
                    savers.append(saver)

                step_states: list[tuple[int, np.ndarray, np.ndarray]] = []
                for step in range(1, total_steps + 1):
                    w = (base_w + step * 0.01).astype(np.float32)
                    b = (base_b + step * 0.01).astype(np.float32)
                    step_states.append((step, w, b))
                last_w, last_b = step_states[-1][1], step_states[-1][2]

                def _run_rank(r: int) -> None:
                    saver = savers[r]
                    try:
                        handles = []
                        for step, w, b in step_states:
                            if len(handles) == max_inflight:
                                result = handles.pop(0).wait(timeout=20.0)
                                assert result is not None
                            reg_w = split(w.shape, 1, r, tp)
                            piece_w = np.ascontiguousarray(w[reg_w.slices])
                            srcs = [
                                ShardSource(fqn="w", global_shape=w.shape, dtype="f32", region=reg_w),
                                ShardSource(
                                    fqn="b",
                                    global_shape=b.shape,
                                    dtype="f32",
                                    region=split(b.shape, 0, 0, 1),
                                    replica_index=r,
                                    n_replicas=tp,
                                ),
                            ]
                            h = saver.save(
                                {
                                    "w": _to_cpu_tensor("w", piece_w),
                                    "b": _to_cpu_tensor("b", b),
                                },
                                step=step,
                                sources=srcs,
                                blobs={f"rng/rank_{r}": f"s{step}-r{r}".encode()},
                                layout={"tp": tp},
                                planner="gathered",
                            )
                            handles.append(h)
                        for h in handles:
                            res = h.wait(timeout=20.0)
                            assert res is not None
                    finally:
                        saver.close(timeout=25.0)

                with ThreadPoolExecutor(max_workers=tp) as pool:
                    for fut in [pool.submit(_run_rank, r) for r in range(tp)]:
                        fut.result(timeout=90.0)

            # 显式跑一轮本地 GC 确认有界保留生效
            storage = S3Storage(s3_cfg)
            try:
                for r in range(tp):
                    ckpt.gc_local(
                        case_dir / f"r{r}",
                        storage,
                        rank=r,
                        dry_run=False,
                        keep_local=keep_local,
                        run_id=run_id,
                    )
                    local_steps = [
                        d.name
                        for d in (case_dir / f"r{r}" / run_id).iterdir()
                        if d.is_dir() and d.name.startswith("step_")
                    ]
                    assert len(local_steps) <= keep_local + 1, (
                        f"rank {r} 本地版本未有界回收: {local_steps}"
                    )

                restored = ckpt.load_object(storage, step=None, device="cpu", run_id=run_id)
                assert restored.step == total_steps
                assert restored.tensors["w"].numpy().tobytes() == last_w.tobytes()
                assert restored.tensors["b"].numpy().tobytes() == last_b.tobytes()

                # 最旧的第 1 步应已被有界保留裁剪
                try:
                    ckpt.load_object(storage, step=1, device="cpu", run_id=run_id)
                except Exception:
                    pass
                else:
                    raise AssertionError("step 1 未被远端有界保留裁剪!")
            finally:
                storage.close()

        # 给 OS 极短时间回收已退出的存储子进程
        time.sleep(0.2)
        snap_after = ResourceSnapshot.capture()

        leaked_children = set(snap_after.child_pids) - set(snap_before.child_pids)
        assert not leaked_children, f"检测到孤儿/残留子进程: {leaked_children}"
        assert snap_after.memfd_count <= snap_before.memfd_count, (
            f"检测到 memfd 泄漏: before={snap_before.memfd_count} after={snap_after.memfd_count}"
        )
        fd_delta = snap_after.open_fds - snap_before.open_fds
        assert fd_delta <= 6, f"检测到 FD 泄漏: before={snap_before.open_fds} after={snap_after.open_fds}"
        assert default_pool().stats.in_use_bytes == 0, (
            f"PinnedBufferPool 未归还: in_use_bytes={default_pool().stats.in_use_bytes}"
        )

        return {
            "detail": (
                f"{total_steps} 步异步多卡+S3+GC 闭环通过 | "
                f"children=0, memfd={snap_after.memfd_count}, fd_delta={fd_delta:+d}, "
                f"rss={snap_after.rss_mib:.1f}MiB"
            ),
            "fd_delta": fd_delta,
            "memfd_after": snap_after.memfd_count,
            "rss_mib": snap_after.rss_mib,
        }

    ctx.run_check(
        stage="S5",
        name="多卡异步三层分离长跑 + GC 有界性 + FD/memfd/子进程零泄漏审计",
        adrs=("ADR-0003", "ADR-0004", "ADR-0005"),
        fn=check_async_long_run_and_resource_leak,
    )
