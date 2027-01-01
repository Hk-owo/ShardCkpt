"""S1 跨引擎差分、同步/异步差分、Resharding 矩阵与 Bit-Flip Fail-Closed 审计。"""

from __future__ import annotations

import shutil
from pathlib import Path
from typing import Any

import numpy as np
import xxhash

import api as ckpt
import native
from async_ import Tensor, get_backend
from audit.framework import AuditContext, SkipCheck
from core import ChecksumError, FormatError
from core.metadata import Device, numpy_dtype
from core.region import split
from saver.config import SaverConfig
from storage.local_load import load_local


def _make_oracle_state(seed: int) -> tuple[dict[str, np.ndarray], dict[str, str]]:
    """构造含非对齐维度、多种 dtype（f32/f16/bf16/i64/u8）的确定性状态。"""
    rng = np.random.default_rng(seed)
    specs: dict[str, tuple[tuple[int, ...], str]] = {
        "embed.weight": ((73, 131), "f32"),         # 质数维度，检验对齐空隙与 split 余数
        "attn.qkv.weight": ((96, 128), "f16"),      # f16
        "mlp.gate.weight": ((64, 90), "bf16"),      # bf16 (raw uint16 承载)
        "norm.weight": ((97,), "f32"),              # 1D Replicate
        "meta.step_ids": ((37, 19), "i64"),         # 整型张量
        "quant.scales": ((128, 17), "u8"),          # uint8
    }
    arrays: dict[str, np.ndarray] = {}
    dtypes: dict[str, str] = {}
    for name, (shape, dt) in specs.items():
        np_dt = numpy_dtype(dt)
        if dt in ("f32", "f16"):
            arr = rng.standard_normal(shape).astype(np_dt)
        elif dt == "bf16":
            arr = rng.integers(0, 65535, size=shape, dtype=np.uint16)
        elif dt == "i64":
            arr = rng.integers(-10**9, 10**9, size=shape, dtype=np.int64)
        else:
            arr = rng.integers(0, 255, size=shape, dtype=np.uint8)
        arrays[name] = np.ascontiguousarray(arr)
        dtypes[name] = dt
    return arrays, dtypes


def _to_device_map(
    arrays: dict[str, np.ndarray], dtypes: dict[str, str], device: str = "cuda:0"
) -> dict[str, Tensor]:
    spec = Device.parse(device)
    backend = get_backend(spec)
    out: dict[str, Tensor] = {}
    for name, arr in arrays.items():
        raw = np.ascontiguousarray(arr).tobytes()
        buf = backend.allocate(len(raw))
        backend.copy_h2d(buf, memoryview(raw))
        out[name] = Tensor(
            name=name,
            buffer=buf,
            device=spec,
            dtype=dtypes[name],
            shape=tuple(int(d) for d in arr.shape),
            backend=backend,
        )
    return out


def _assert_byte_equal_state(
    got: dict[str, np.ndarray], want: dict[str, np.ndarray], label: str
) -> None:
    assert set(got) == set(want), f"{label}: 张量集合不一致 {set(got) ^ set(want)}"
    for name, w in want.items():
        gb = np.ascontiguousarray(got[name]).tobytes()
        wb = np.ascontiguousarray(w).tobytes()
        if gb != wb:
            pos = next(i for i, (a, b) in enumerate(zip(gb, wb)) if a != b)
            raise AssertionError(
                f"{label}: {name} 字节不匹配 (offset={pos}, len={len(wb)})"
            )


def _hash_file(path: Path) -> str:
    return xxhash.xxh64(path.read_bytes()).hexdigest()


def run(ctx: AuditContext) -> None:
    ctx.console.print("\n[bold cyan]=== S1: 跨引擎差分 / 同步-异步差分 / Resharding / Bit-Flip 审计 ===[/]")

    def check_native_vs_python_diff(case_dir: Path) -> dict[str, Any]:
        if not native.available():
            raise SkipCheck("ckpt_native 未构建，无法做 native vs python 差分")

        arrays, dtypes = _make_oracle_state(ctx.seed)
        blobs = {
            "rng/rank_0": b"deterministic-rng-state-" + bytes(range(64)),
            "scheduler/state": b'{"lr": 1e-4, "step": 7}',
        }
        py_root = case_dir / "py"
        nat_root = case_dir / "nat"

        rep_py = ckpt.save_local(
            _to_device_map(arrays, dtypes),
            py_root,
            step=7,
            blobs=blobs,
            layout={"tp": 1, "dp": 1},
            engine="python",
        )
        rep_nat = ckpt.save_local(
            _to_device_map(arrays, dtypes),
            nat_root,
            step=7,
            blobs=blobs,
            layout={"tp": 1, "dp": 1},
            engine="native",
        )
        assert rep_py.engine == "python"
        assert rep_nat.engine == "native"

        # 逐字节比对数据文件、.metadata 与 COMMIT
        for fname in (rep_py.file, ".metadata", "COMMIT"):
            f_py = py_root / "step_7" / fname
            f_nat = nat_root / "step_7" / fname
            assert f_py.read_bytes() == f_nat.read_bytes(), (
                f"native 与 python 产物 {fname} 字节不一致! "
                f"py={_hash_file(f_py)} nat={_hash_file(f_nat)}"
            )

        # 交叉读取：native 写 -> python 读，python 写 -> native 读
        for label, root, eng in (
            ("nat->py", nat_root, "python"),
            ("py->nat", py_root, "native"),
            ("nat->nat", nat_root, "native"),
        ):
            loaded = load_local(root, step=7, device="cuda:0", engine=eng)
            _assert_byte_equal_state(
                {k: v.numpy() for k, v in loaded.tensors.items()}, arrays, label
            )
            assert loaded.blobs == blobs, f"{label}: blobs 不一致"

        return {
            "detail": f"native vs python 产物逐字节一致 ({rep_nat.file_size}B, xxh64={_hash_file(nat_root / 'step_7' / rep_nat.file)})",
            "file_size": rep_nat.file_size,
        }

    ctx.run_check(
        stage="S1",
        name="Native(O_DIRECT+io_uring) vs Python 跨引擎逐字节差分",
        adrs=("ADR-0006", "ADR-0008"),
        fn=check_native_vs_python_diff,
    )

    def check_sync_vs_async_diff(case_dir: Path) -> dict[str, Any]:
        arrays, dtypes = _make_oracle_state(ctx.seed + 1)
        sync_root = case_dir / "sync"
        async_root = case_dir / "async"

        cfg = SaverConfig(local_root=async_root, max_inflight=2)
        ckpt.start_saver(cfg)
        try:
            handles = []
            expected_by_step: dict[int, dict[str, np.ndarray]] = {}
            for step in (2, 4, 6):
                step_arrays = {
                    k: (v + step).astype(v.dtype) if v.dtype != np.uint8 else np.bitwise_xor(v, step)
                    for k, v in arrays.items()
                }
                expected_by_step[step] = step_arrays
                blobs = {"rng/rank_0": f"step-{step}".encode()}

                ckpt.save_local(
                    _to_device_map(step_arrays, dtypes),
                    sync_root,
                    step=step,
                    blobs=blobs,
                    layout={"tp": 1},
                )
                h = ckpt.save_async(
                    _to_device_map(step_arrays, dtypes),
                    step=step,
                    blobs=blobs,
                    layout={"tp": 1},
                    upload=False,
                )
                handles.append((step, h))

            for step, h in handles:
                res = h.wait(timeout=15.0)
                assert res is not None and res.step == step
        finally:
            ckpt.close_saver(timeout=15.0)

        for step, expected in expected_by_step.items():
            # 逐文件哈希比对 sync 与 async 落盘结果
            for fname in ("__0_0.distcp", ".metadata"):
                assert (sync_root / f"step_{step}" / fname).read_bytes() == (
                    async_root / f"step_{step}" / fname
                ).read_bytes(), f"step_{step}/{fname} sync vs async 字节不一致"

            got = load_local(async_root, step=step, device="cuda:0")
            _assert_byte_equal_state(
                {k: v.numpy() for k, v in got.tensors.items()}, expected, f"async step={step}"
            )
        return {"detail": "3 步 sync vs async 落盘数据与索引逐字节完全一致"}

    ctx.run_check(
        stage="S1",
        name="Sync(save_local) vs Async(save_async/memfd) 逐字节差分",
        adrs=("ADR-0005", "ADR-0006"),
        fn=check_sync_vs_async_diff,
    )

    def check_resharding_matrix(case_dir: Path) -> dict[str, Any]:
        arrays, dtypes = _make_oracle_state(ctx.seed + 2)
        root = case_dir / "tp1_src"
        ckpt.save_local(
            _to_device_map(arrays, dtypes),
            root,
            step=10,
            layout={"tp": 1},
        )
        shard_dims = {k: 1 for k, v in arrays.items() if v.ndim == 2}

        # 独立于 split() 的 FSDP2 余数分配常量真值：131 列均分 3 份 -> [44, 44, 43]
        embed_tp3_bounds = ((0, 44), (44, 44), (88, 43))

        checked = 0
        for target_tp in (1, 2, 3, 4, 5):
            for strategy in ("whole", "strided"):
                reassembled: dict[str, list[np.ndarray]] = {k: [] for k in arrays}
                for tp_rank in range(target_tp):
                    rep = load_local(
                        root,
                        step=10,
                        device="cpu",
                        tp=target_tp,
                        tp_rank=tp_rank,
                        shard_dims=shard_dims,
                        column_strategy=strategy,
                    )
                    for k, tensor in rep.tensors.items():
                        arr = tensor.numpy()
                        if k in shard_dims:
                            if target_tp == 3 and k == "embed.weight":
                                start, length = embed_tp3_bounds[tp_rank]
                                ref_slice = arrays[k][:, start : start + length]
                                assert arr.shape == ref_slice.shape, (
                                    f"TP=3 rank={tp_rank} {k} 形状错误: {arr.shape} != {ref_slice.shape}"
                                )
                                assert arr.tobytes() == np.ascontiguousarray(ref_slice).tobytes(), (
                                    f"TP=3 rank={tp_rank} strategy={strategy} {k} 独立余数边界不匹配"
                                )
                            expected_slice = arrays[k][
                                split(arrays[k].shape, shard_dims[k], tp_rank, target_tp).slices
                            ]
                            assert arr.tobytes() == np.ascontiguousarray(expected_slice).tobytes(), (
                                f"TP={target_tp} rank={tp_rank} strategy={strategy} {k} 分片错误"
                            )
                            reassembled[k].append(arr)
                        else:
                            assert arr.tobytes() == arrays[k].tobytes()
                            if tp_rank == 0:
                                reassembled[k].append(arr)
                # 拼回全局张量校验
                for k, pieces in reassembled.items():
                    full = np.concatenate(pieces, axis=shard_dims[k]) if k in shard_dims else pieces[0]
                    assert full.tobytes() == arrays[k].tobytes(), f"拼回全局失败 {k}"
                checked += 1

        return {"detail": f"完成 {checked} 组 TP(1..5) × strategy(whole/strided) 重切分拼回逐字节校验"}

    ctx.run_check(
        stage="S1",
        name="Resharding 矩阵 (TP=1..5 × whole/strided 非整除重切分)",
        adrs=("ADR-0007",),
        fn=check_resharding_matrix,
    )

    def check_bitflip_fail_closed(case_dir: Path) -> dict[str, Any]:
        arrays, dtypes = _make_oracle_state(ctx.seed + 3)
        base_root = case_dir / "clean"
        rep = ckpt.save_local(
            _to_device_map(arrays, dtypes),
            base_root,
            step=1,
            blobs={"rng/rank_0": b"0123456789abcdef" * 16},
            layout={"tp": 1},
        )
        # 逐类文件 × (载荷首/中/尾 1-bit 翻转 + 截断) 注入，断言 100% fail-closed
        # 注意：.distcp 末尾有 O_DIRECT 4096B 对齐零填充，因此数据文件按 .metadata 中的真实载荷区间翻转
        first_tensor = next(iter(rep.index.tensors.values()))
        first_shard = first_tensor.shards[0]
        blob_entry = rep.index.blobs["rng/rank_0"]

        distcp_orig = (base_root / "step_1" / rep.file).read_bytes()
        distcp_offsets = [
            ("tensor_head", first_shard.byte_offset),
            ("tensor_mid", first_shard.byte_offset + first_shard.length // 2),
            ("tensor_tail", first_shard.byte_offset + first_shard.length - 1),
            ("blob_head", blob_entry.byte_offset),
            ("blob_tail", blob_entry.byte_offset + blob_entry.length - 1),
        ]
        cases = 0
        for mname, off in distcp_offsets:
            mut_root = case_dir / f"mut_distcp_{mname}"
            shutil.copytree(base_root, mut_root)
            mutated = bytearray(distcp_orig)
            mutated[off] ^= 0x01
            (mut_root / "step_1" / rep.file).write_bytes(bytes(mutated))
            try:
                load_local(mut_root, step=1, device="cpu", verify_crc=True)
            except (ChecksumError, FormatError):
                cases += 1
            else:
                raise AssertionError(f"静默放行损坏数据文件! mutation={mname} offset={off}")

        # .distcp 截断 + .metadata / COMMIT 首中尾翻转与截断
        for fname in (rep.file, ".metadata", "COMMIT"):
            orig_bytes = (base_root / "step_1" / fname).read_bytes()
            mutations: list[tuple[str, bytes]] = [
                ("truncate", orig_bytes[: max(1, len(orig_bytes) - 7)]),
            ]
            if fname != rep.file:
                mutations.extend(
                    [
                        ("flip_head", bytes([orig_bytes[0] ^ 0x01]) + orig_bytes[1:]),
                        (
                            "flip_mid",
                            orig_bytes[: len(orig_bytes) // 2]
                            + bytes([orig_bytes[len(orig_bytes) // 2] ^ 0x80])
                            + orig_bytes[len(orig_bytes) // 2 + 1 :],
                        ),
                        ("flip_tail", orig_bytes[:-1] + bytes([orig_bytes[-1] ^ 0x01])),
                    ]
                )
            for mname, mutated in mutations:
                mut_root = case_dir / f"mut_{fname}_{mname}"
                shutil.copytree(base_root, mut_root)
                (mut_root / "step_1" / fname).write_bytes(mutated)
                try:
                    load_local(mut_root, step=1, device="cpu", verify_crc=True)
                except (ChecksumError, FormatError):
                    cases += 1
                else:
                    raise AssertionError(
                        f"静默放行损坏文件! file={fname}, mutation={mname}"
                    )

        return {"detail": f"全部 {cases} 组载荷 1-bit 翻转与截断注入均 100% fail-closed 拦截"}

    ctx.run_check(
        stage="S1",
        name="全产物 1-bit 翻转与截断 Fail-Closed 审计",
        adrs=("ADR-0001", "ADR-0008"),
        fn=check_bitflip_fail_closed,
    )
