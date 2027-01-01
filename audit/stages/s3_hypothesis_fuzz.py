"""S3 Hypothesis 属性测试 & Model-Based 状态机模糊测试（Planner Resharding + CAS/GC/run_id）。"""

from __future__ import annotations

import shutil
import tempfile
from pathlib import Path
from typing import Any

import numpy as np
import s3_stub
from hypothesis import HealthCheck, Phase, given, seed, settings
from hypothesis import strategies as st
from hypothesis.stateful import RuleBasedStateMachine, invariant, rule, run_state_machine_as_test

import api as ckpt
from async_ import Tensor, get_backend
from audit.framework import AuditContext
from commit.gc import REMOTE
from commit.generation import FencedError, Generation, next_run_id
from core import FormatError
from core.metadata import Device, numpy_dtype
from core.region import split
from planner.save_plan import ShardSource
from storage.object import S3Config, S3Storage


def _export_metadata(server: s3_stub.StubS3Server, base: Path) -> None:
    for key, payload in s3_stub.iter_objects(server):
        if Path(key).name in {"STATUS", "COMMIT", ".metadata"}:
            target = base / "remote" / key.lstrip("/")
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(payload)


def _to_cpu_tensor(name: str, arr: np.ndarray, dtype_str: str) -> Tensor:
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


def run(ctx: AuditContext) -> None:
    ctx.console.print("\n[bold cyan]=== S3: Hypothesis 属性测试 & Model-Based 状态机模糊测试 ===[/]")

    max_examples_plan = 25 if ctx.profile == "fast" else 60
    max_examples_fsm = 12 if ctx.profile == "fast" else 30
    stateful_steps = 15 if ctx.profile == "fast" else 28

    def check_planner_resharding_fuzz(case_dir: Path) -> dict[str, Any]:
        run_count = 0

        with s3_stub.start() as srv:
            @seed(ctx.seed)
            @settings(
                max_examples=max_examples_plan,
                deadline=None,
                database=None,
                suppress_health_check=[HealthCheck.too_slow],
                phases=[Phase.explicit, Phase.generate, Phase.shrink],
            )
            @given(
                d0=st.integers(min_value=5, max_value=37),
                d1=st.integers(min_value=5, max_value=41),
                src_tp=st.integers(min_value=1, max_value=4),
                dst_tp=st.integers(min_value=1, max_value=5),
                shard_dim=st.sampled_from([0, 1]),
                dtype_str=st.sampled_from(["f32", "f16", "bf16", "i64", "u8"]),
                data_seed=st.integers(min_value=0, max_value=2**31 - 1),
            )
            def _prop(
                d0: int,
                d1: int,
                src_tp: int,
                dst_tp: int,
                shard_dim: int,
                dtype_str: str,
                data_seed: int,
            ) -> None:
                nonlocal run_count
                run_count += 1
                rng = np.random.default_rng(data_seed)
                np_dt = numpy_dtype(dtype_str)
                if dtype_str in ("f32", "f16"):
                    global_arr = rng.standard_normal((d0, d1)).astype(np_dt)
                elif dtype_str == "bf16":
                    global_arr = rng.integers(0, 65535, size=(d0, d1), dtype=np.uint16)
                elif dtype_str == "i64":
                    global_arr = rng.integers(-10**7, 10**7, size=(d0, d1), dtype=np.int64)
                else:
                    global_arr = rng.integers(0, 255, size=(d0, d1), dtype=np.uint8)
                global_arr = np.ascontiguousarray(global_arr)
                rep_arr = rng.integers(0, 100, size=(d0,), dtype=np.int64)

                base = Path(tempfile.mkdtemp(dir=case_dir))
                storage = S3Storage(
                    S3Config(
                        bucket="ckpt",
                        prefix=f"fuzz_{run_count}",
                        endpoint_url=srv.endpoint_url,
                        access_key_id="k",
                        secret_access_key="s",
                    )
                )
                try:
                    ranks = list(range(src_tp))
                    gen = ckpt.begin_upload(storage, step=1, ranks=ranks)
                    for r in ranks:
                        reg = split(global_arr.shape, shard_dim, r, src_tp)
                        piece = np.ascontiguousarray(global_arr[reg.slices])
                        sources = [
                            ShardSource(
                                fqn="w",
                                global_shape=global_arr.shape,
                                dtype=dtype_str,
                                region=reg,
                            ),
                            ShardSource(
                                fqn="b",
                                global_shape=rep_arr.shape,
                                dtype="i64",
                                region=split(rep_arr.shape, 0, 0, 1),
                                replica_index=r,
                                n_replicas=src_tp,
                            ),
                        ]
                        tensors = {
                            "w": _to_cpu_tensor("w", piece, dtype_str),
                            "b": _to_cpu_tensor("b", rep_arr, "i64"),
                        }
                        r_root = base / f"r{r}"
                        ckpt.save_local(
                            tensors, r_root, step=1, sources=sources, rank=r, layout={"tp": src_tp}
                        )
                        ckpt.upload_local(r_root, storage, step=1, rank=r, generation=gen)
                    ckpt.finalize_upload(
                        storage, step=1, ranks=ranks, generation=gen, layout={"tp": src_tp}
                    )
                    # 用随机 dst_tp 重切分读出并拼回，与 global_arr 逐字节比对
                    pieces: list[np.ndarray] = []
                    for dr in range(dst_tp):
                        got = ckpt.load_object(
                            storage,
                            step=1,
                            device="cpu",
                            tp=dst_tp,
                            tp_rank=dr,
                            shard_dims={"w": shard_dim},
                        )
                        pieces.append(got.tensors["w"].numpy())
                        assert got.tensors["b"].numpy().tobytes() == rep_arr.tobytes()
                    rebuilt = np.concatenate(pieces, axis=shard_dim)
                    assert rebuilt.tobytes() == global_arr.tobytes(), (
                        f"Resharding 字节不匹配: shape={(d0, d1)} {dtype_str} "
                        f"dim={shard_dim} tp {src_tp}->{dst_tp}"
                    )
                finally:
                    storage.close()
            try:
                _prop()
            finally:
                _export_metadata(srv, case_dir)
        return {"detail": f"Hypothesis 完成 {run_count} 组随机维度/dtype/TP 重切分全链路属性校验"}

    ctx.run_check(
        stage="S3",
        name="Hypothesis 随机维度/dtype/TP Resharding 属性模糊测试",
        adrs=("ADR-0007", "ADR-0008"),
        fn=check_planner_resharding_fuzz,
    )

    def check_cas_gc_runid_state_machine(case_dir: Path) -> dict[str, Any]:
        keep_remote = 2
        keep_local = 1
        ranks = (0, 1)

        @seed(ctx.seed)
        class CkptProtocolStateMachine(RuleBasedStateMachine):
            """同时模糊测试：单点 STATUS CAS、落后写者 fence、无租约 GC、有界保留与 run_id 隔离。"""

            def __init__(self) -> None:
                super().__init__()
                self.base = Path(tempfile.mkdtemp(dir=case_dir))
                self._srv_ctx = s3_stub.start()
                self.srv = self._srv_ctx.__enter__()
                self.storage = S3Storage(
                    S3Config(
                        bucket="ckpt",
                        prefix="fsm",
                        endpoint_url=self.srv.endpoint_url,
                        access_key_id="k",
                        secret_access_key="s",
                    )
                )
                self.runs: list[str] = ["run_0001"]
                self.current_run: str = "run_0001"
                # Oracle: run_id -> {step: (gen_id, expected_value_int)}
                self.oracle_committed: dict[str, dict[int, tuple[str, int]]] = {"run_0001": {}}
                # Active attempts: list of (run_id, step, Generation, val_int, uploaded_ranks_set)
                self.attempts: list[tuple[str, int, Generation, int, set[int]]] = []
                # Latest active generation per (run_id, step)
                self.latest_active: dict[tuple[str, int], Generation] = {}
                self.next_val = 1

            def teardown(self) -> None:
                try:
                    _export_metadata(self.srv, self.base)
                finally:
                    self.storage.close()
                    self._srv_ctx.__exit__(None, None, None)

            def _local_root(self, run_id: str, rank: int) -> Path:
                return self.base / f"rank_{rank}"

            def _save_attempt_local(self, run_id: str, step: int, val: int) -> None:
                arr = np.full((8, 8), val, dtype=np.int64)
                for r in ranks:
                    reg = split(arr.shape, 1, r, len(ranks))
                    piece = np.ascontiguousarray(arr[reg.slices])
                    srcs = [
                        ShardSource(fqn="w", global_shape=arr.shape, dtype="i64", region=reg)
                    ]
                    r_root = self._local_root(run_id, r)
                    # P0-14 禁止原地覆盖已提交本地 step，新尝试前清理旧本地目录
                    step_dir = r_root / run_id / f"step_{step}"
                    if step_dir.exists():
                        shutil.rmtree(step_dir)
                    ckpt.save_local(
                        {"w": _to_cpu_tensor("w", piece, "i64")},
                        r_root,
                        step=step,
                        sources=srcs,
                        rank=r,
                        run_id=run_id,
                        layout={"tp": len(ranks)},
                    )

            @rule(step=st.integers(min_value=1, max_value=6))
            def begin_attempt(self, step: int) -> None:
                run_id = self.current_run
                gen = ckpt.begin_upload(self.storage, step=step, ranks=list(ranks), run_id=run_id)
                val = self.next_val
                self.next_val += 1
                self._save_attempt_local(run_id, step, val)
                self.attempts.append((run_id, step, gen, val, set()))
                self.latest_active[(run_id, step)] = gen

            @rule(idx=st.integers(min_value=0, max_value=20), rank=st.sampled_from([0, 1]))
            def upload_one_rank(self, idx: int, rank: int) -> None:
                if not self.attempts:
                    return
                pos = idx % len(self.attempts)
                run_id, step, gen, val, uploaded = self.attempts[pos]
                # 仅在对应本地版本存在且仍是该尝试数据时上传
                local_step_dir = self._local_root(run_id, rank) / run_id / f"step_{step}"
                if not (local_step_dir / "COMMIT").is_file():
                    return

                active_gen = self.latest_active.get((run_id, step))
                is_stale = active_gen != gen
                if is_stale:
                    try:
                        ckpt.upload_local(
                            self._local_root(run_id, rank),
                            self.storage,
                            step=step,
                            rank=rank,
                            generation=gen,
                            run_id=run_id,
                        )
                    except FencedError:
                        return
                    raise AssertionError(
                        f"落后代际未被 fence! run={run_id} step={step} gen={gen.id} active={active_gen}"
                    )
                else:
                    # 只有最新代际的本地目录才匹配本次尝试的 val
                    ckpt.upload_local(
                        self._local_root(run_id, rank),
                        self.storage,
                        step=step,
                        rank=rank,
                        generation=gen,
                        run_id=run_id,
                    )
                    uploaded.add(rank)

            @rule(idx=st.integers(min_value=0, max_value=20))
            def finalize_attempt(self, idx: int) -> None:
                if not self.attempts:
                    return
                pos = idx % len(self.attempts)
                run_id, step, gen, val, uploaded = self.attempts[pos]
                active_gen = self.latest_active.get((run_id, step))
                committed = self.oracle_committed[run_id].get(step)
                if committed == (gen.id, val):
                    result = ckpt.finalize_upload(
                        self.storage, step=step, ranks=list(ranks),
                        generation=gen, keep=keep_remote, run_id=run_id,
                    )
                    assert result.generation == gen.id
                    return

                if active_gen != gen:
                    try:
                        ckpt.finalize_upload(
                            self.storage,
                            step=step,
                            ranks=list(ranks),
                            generation=gen,
                            keep=keep_remote,
                            run_id=run_id,
                        )
                    except FencedError:
                        return
                    raise AssertionError(f"失效代际 finalize 未被拒绝: {gen.id}, active={active_gen}")

                if uploaded != set(ranks):
                    # 未齐备必报错
                    try:
                        ckpt.finalize_upload(
                            self.storage,
                            step=step,
                            ranks=list(ranks),
                            generation=gen,
                            keep=keep_remote,
                            run_id=run_id,
                        )
                    except FormatError:
                        return
                    raise AssertionError(f"未齐备分片竟 finalize 成功: uploaded={uploaded}")

                # 若 step 已被新版本 retention 裁剪，仍可能被重新提交；记录到 Oracle
                ckpt.finalize_upload(
                    self.storage,
                    step=step,
                    ranks=list(ranks),
                    generation=gen,
                    keep=keep_remote,
                    run_id=run_id,
                )
                self.oracle_committed[run_id][step] = (gen.id, val)
                # 按 retention=keep_remote 更新 Oracle 预期留存窗口
                steps_sorted = sorted(self.oracle_committed[run_id])
                while len(steps_sorted) > keep_remote:
                    oldest = steps_sorted.pop(0)
                    self.oracle_committed[run_id].pop(oldest, None)
                    self._invalidate_step(run_id, oldest)

            def _invalidate_step(self, run_id: str, step: int) -> None:
                self.latest_active.pop((run_id, step), None)
                # 保留历史尝试供后续规则验证 fence，已回收的分片不再可用。
                for rid, old_step, _, _, old_uploads in self.attempts:
                    if (rid, old_step) == (run_id, step):
                        old_uploads.clear()

            @rule(rank=st.sampled_from([0, 1]))
            def run_gc_local(self, rank: int) -> None:
                report = ckpt.gc_local(
                    self._local_root(self.current_run, rank),
                    self.storage,
                    rank=rank,
                    dry_run=False,
                    keep_local=keep_local,
                    run_id=self.current_run,
                )
                for deleted in report.deleted:
                    if deleted.location == REMOTE and deleted.generation is None:
                        self._invalidate_step(self.current_run, deleted.step)

            @rule()
            def switch_new_run_id(self) -> None:
                if len(self.runs) >= 3:
                    return
                new_id = next_run_id(self.storage)
                if new_id in self.oracle_committed:
                    new_id = f"run_{len(self.runs) + 1:04d}"
                self.runs.append(new_id)
                self.current_run = new_id
                self.oracle_committed[new_id] = {}

            @invariant()
            def oracle_matches_remote_recovery(self) -> None:
                for run_id, committed in self.oracle_committed.items():
                    if not committed:
                        continue
                    latest_step = max(committed)
                    _gen_id, expected_val = committed[latest_step]
                    loaded = ckpt.load_object(self.storage, step=None, device="cpu", run_id=run_id)
                    assert loaded.step == latest_step, (
                        f"run={run_id}: 远端最新 step={loaded.step} != Oracle {latest_step}"
                    )
                    arr = loaded.tensors["w"].numpy()
                    assert np.all(arr == expected_val), (
                        f"run={run_id} step={latest_step}: 恢复值与 Oracle 不一致"
                    )

        run_state_machine_as_test(
            CkptProtocolStateMachine,
            settings=settings(
                max_examples=max_examples_fsm,
                stateful_step_count=stateful_steps,
                deadline=None,
                database=None,
                suppress_health_check=[HealthCheck.too_slow],
            ),
        )
        return {
            "detail": f"CAS/Fence/GC/Retention/run_id 状态机通过 {max_examples_fsm} 轮 × {stateful_steps} 步随机序列与每步 Oracle 不变量核验"
        }

    ctx.run_check(
        stage="S3",
        name="Hypothesis RuleBasedStateMachine (CAS+Fence+GC+run_id 联合状态机)",
        adrs=("ADR-0001", "ADR-0002", "ADR-0003", "ADR-0009"),
        fn=check_cas_gc_runid_state_machine,
    )
