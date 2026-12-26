"""S4 真实本地 S3 (moto) + aiohttp 可编程故障注入代理全链路审计。"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

import api as ckpt
import s3_stub
from async_ import Tensor, get_backend
from commit.generation import FencedError
from core import ChecksumError
from core.metadata import Device
from storage.object import S3Config, S3Storage

from audit.framework import AuditContext
from audit.proxy import FaultProxyServer, FaultRule, start_moto_s3


def _make_tensor(name: str, arr: np.ndarray, dtype_str: str = "f32") -> Tensor:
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
    ctx.console.print("\n[bold cyan]=== S4: 真实本地 S3 (moto) & aiohttp 故障注入代理全链路审计 ===[/]")

    def check_moto_real_s3_e2e(case_dir: Path) -> dict[str, Any]:
        rng = np.random.default_rng(ctx.seed + 40)
        arr = rng.standard_normal((128, 128)).astype(np.float32)
        local_root = case_dir / "rank_0"
        ckpt.save_local({"w": _make_tensor("w", arr)}, local_root, step=5, layout={"tp": 1})

        with start_moto_s3(bucket="ckpt") as moto_url:
            storage = S3Storage(
                S3Config(
                    bucket="ckpt",
                    prefix="moto_audit",
                    endpoint_url=moto_url,
                    access_key_id="testing",
                    secret_access_key="testing",
                    checksum_algorithm="CRC32",
                )
            )
            try:
                gen = ckpt.begin_upload(storage, step=5, ranks=[0])
                ckpt.upload_local(local_root, storage, step=5, rank=0, generation=gen)
                ckpt.finalize_upload(storage, step=5, ranks=[0], generation=gen, layout={"tp": 1})

                restored = ckpt.load_object(storage, step=5, device="cpu")
                assert restored.tensors["w"].numpy().tobytes() == arr.tobytes()
                return {"detail": f"真实 moto S3 HTTP 栈 + CRC32 + CAS 条件写全链路通过 (gen={gen.id})"}
            finally:
                storage.close()

    ctx.run_check(
        stage="S4",
        name="真实本地 S3 (moto) + boto3 HTTP/CRC32/CAS 契约审计",
        adrs=("ADR-0002", "ADR-0008"),
        fn=check_moto_real_s3_e2e,
    )

    def check_multipart_conditional_over_proxy(case_dir: Path) -> dict[str, Any]:
        # 6 MiB > 5 MiB multipart_threshold，触发真实 CreateMultipartUpload -> UploadPart -> CompleteMultipartUpload
        rng = np.random.default_rng(ctx.seed + 41)
        big_arr = rng.integers(0, 255, size=(6 * 1024 * 1024,), dtype=np.uint8)
        local_root = case_dir / "rank_0"
        ckpt.save_local({"big": _make_tensor("big", big_arr, "u8")}, local_root, step=1, layout={"tp": 1})

        with s3_stub.start() as srv, FaultProxyServer(srv.endpoint_url) as proxy:
            storage = S3Storage(
                S3Config(
                    bucket="ckpt",
                    prefix="mpu_audit",
                    endpoint_url=proxy.endpoint_url,
                    access_key_id="k",
                    secret_access_key="s",
                    multipart_threshold=5 * 1024 * 1024,
                    part_size=5 * 1024 * 1024,
                )
            )
            try:
                gen = ckpt.begin_upload(storage, step=1, ranks=[0])
                ckpt.upload_local(local_root, storage, step=1, rank=0, generation=gen)
                ckpt.finalize_upload(storage, step=1, ranks=[0], generation=gen, layout={"tp": 1})

                # 核验代理日志确实走了 multipart（uploads / uploadId）
                mpu_calls = [
                    log for log in proxy.logs if "uploads" in log.query or "uploadId" in log.query
                ]
                assert len(mpu_calls) >= 3, f"未观察到 multipart HTTP 请求: {len(mpu_calls)}"

                got = ckpt.load_object(storage, step=1, device="cpu")
                assert got.tensors["big"].numpy().tobytes() == big_arr.tobytes()
                return {
                    "detail": f"6 MiB 分片 multipart 条件上传 + 恢复逐字节一致 (HTTP multipart 请求数={len(mpu_calls)})"
                }
            finally:
                storage.close()

    ctx.run_check(
        stage="S4",
        name="Multipart 大文件条件写与代理请求审计",
        adrs=("ADR-0002", "ADR-0008"),
        fn=check_multipart_conditional_over_proxy,
    )

    def check_download_503_and_wire_bitflip(case_dir: Path) -> dict[str, Any]:
        rng = np.random.default_rng(ctx.seed + 42)
        arr = rng.standard_normal((128, 64)).astype(np.float32)
        local_root = case_dir / "rank_0"
        ckpt.save_local({"w": _make_tensor("w", arr)}, local_root, step=2, layout={"tp": 1})

        with s3_stub.start() as srv, FaultProxyServer(srv.endpoint_url) as proxy:
            storage = S3Storage(
                S3Config(
                    bucket="ckpt",
                    prefix="fault_audit",
                    endpoint_url=proxy.endpoint_url,
                    access_key_id="k",
                    secret_access_key="s",
                    checksum_algorithm=None,  # 专门让载荷损坏穿透到 ShardCkpt 本地分块 CRC-32C 层验证
                )
            )
            try:
                gen = ckpt.begin_upload(storage, step=2, ranks=[0])
                ckpt.upload_local(local_root, storage, step=2, rank=0, generation=gen)
                ckpt.finalize_upload(storage, step=2, ranks=[0], generation=gen, layout={"tp": 1})

                # 1) 注入一次 503 到 .distcp GET -> 应自动退避重试并成功
                proxy.clear_rules()
                rule_503 = proxy.add_rule(
                    FaultRule(
                        name="get_distcp_503",
                        predicate=lambda m, p, _h: m == "GET" and p.endswith(".distcp"),
                        action="status:503",
                        max_triggers=1,
                    )
                )
                rep1 = ckpt.load_object(
                    storage, step=2, device="cpu", download_retries=3, download_backoff=0.02
                )
                assert rule_503.triggered == 1
                assert rep1.tensors["w"].numpy().tobytes() == arr.tobytes()

                # 2) 注入一次网络层静默 1-byte 翻转 -> 本地分块 CRC-32C 捕获并定向重下 1 次成功
                proxy.clear_rules()
                rule_flip_once = proxy.add_rule(
                    FaultRule(
                        name="wire_bitflip_once",
                        predicate=lambda m, p, _h: m == "GET" and p.endswith(".distcp"),
                        action="corrupt_body_byte:64:strip_s3_crc",
                        max_triggers=1,
                    )
                )
                rep2 = ckpt.load_object(
                    storage, step=2, device="cpu", download_retries=2, download_backoff=0.02
                )
                assert rule_flip_once.triggered == 1
                assert rep2.tensors["w"].numpy().tobytes() == arr.tobytes()

                # 3) 持久静默篡改（重下依然坏）-> 必须 fail-closed 抛 ChecksumError
                proxy.clear_rules()
                proxy.add_rule(
                    FaultRule(
                        name="wire_bitflip_always",
                        predicate=lambda m, p, _h: m == "GET" and p.endswith(".distcp"),
                        action="corrupt_body_byte:64:strip_s3_crc",
                        max_triggers=10,
                    )
                )
                try:
                    ckpt.load_object(
                        storage, step=2, device="cpu", download_retries=2, download_backoff=0.02
                    )
                except ChecksumError:
                    pass
                else:
                    raise AssertionError("持久网络静默位翻转未被 ChecksumError fail-closed 拦截!")

                return {
                    "detail": "503 重试恢复 + 单次线缆位翻转 CRC 定向重下 + 持久篡改 ChecksumError fail-closed 全通过"
                }
            finally:
                storage.close()

    ctx.run_check(
        stage="S4",
        name="HTTP 503 重试 & 线缆静默位翻转 CRC 定向重下/Fail-Closed",
        adrs=("ADR-0008",),
        fn=check_download_503_and_wire_bitflip,
    )

    def check_412_fence_and_hot_local_fallback(case_dir: Path) -> dict[str, Any]:
        rng = np.random.default_rng(ctx.seed + 43)
        arr = rng.standard_normal((64, 64)).astype(np.float32)
        local_root = case_dir / "rank_0"
        ckpt.save_local({"w": _make_tensor("w", arr)}, local_root, step=1, layout={"tp": 1})

        with s3_stub.start() as srv, FaultProxyServer(srv.endpoint_url) as proxy:
            storage = S3Storage(
                S3Config(
                    bucket="ckpt",
                    prefix="fence_fallback",
                    endpoint_url=proxy.endpoint_url,
                    access_key_id="k",
                    secret_access_key="s",
                )
            )
            try:
                # 先正常提交 step 1
                gen1 = ckpt.begin_upload(storage, step=1, ranks=[0])
                ckpt.upload_local(local_root, storage, step=1, rank=0, generation=gen1)
                ckpt.finalize_upload(storage, step=1, ranks=[0], generation=gen1, layout={"tp": 1})

                # 验证本地热副本直读（source == "local"）
                hot_rep = ckpt.load_checkpoint(
                    storage, local_root=local_root, step=1, device="cpu", prefer_local=True
                )
                assert hot_rep.source == "local", f"预期热副本命中，实际 source={hot_rep.source}"
                assert hot_rep.tensors["w"].numpy().tobytes() == arr.tobytes()

                # 破坏本地热副本 .distcp，验证自动回落远端下载并逐字节一致
                distcp_path = local_root / "step_1" / "__0_0.distcp"
                raw = bytearray(distcp_path.read_bytes())
                raw[32] ^= 0xFF
                distcp_path.write_bytes(bytes(raw))

                fb_rep = ckpt.load_checkpoint(
                    storage,
                    local_root=local_root,
                    step=1,
                    device="cpu",
                    prefer_local=True,
                    fallback_on_local_error=True,
                )
                assert fb_rep.source == "object", f"热副本损坏应回落 object，实际 {fb_rep.source}"
                assert fb_rep.tensors["w"].numpy().tobytes() == arr.tobytes()

                # 在 step 2 finalize 时注入 412 PreconditionFailed，断言抛 FencedError 且 step 2 不可见
                ckpt.save_local({"w": _make_tensor("w", arr + 1.0)}, local_root, step=2, layout={"tp": 1})
                gen2 = ckpt.begin_upload(storage, step=2, ranks=[0])
                ckpt.upload_local(local_root, storage, step=2, rank=0, generation=gen2)

                proxy.clear_rules()
                proxy.add_rule(
                    FaultRule(
                        name="status_cas_412",
                        predicate=lambda m, p, h: m == "PUT" and p.endswith("/STATUS") and "If-Match" in h,
                        action="status:412",
                        max_triggers=1,
                    )
                )
                try:
                    ckpt.finalize_upload(storage, step=2, ranks=[0], generation=gen2, layout={"tp": 1})
                except FencedError:
                    pass
                else:
                    raise AssertionError("STATUS CAS 412 未触发 FencedError!")

                latest = ckpt.load_object(storage, step=None, device="cpu")
                assert latest.step == 1, f"被 fence 的 step 2 竟可见! latest={latest.step}"
                return {
                    "detail": "热副本直读 -> 本地损坏自动回落远端 -> CAS 412 FencedError 阻断 全通过"
                }
            finally:
                storage.close()

    ctx.run_check(
        stage="S4",
        name="热副本损坏回落远端 & STATUS CAS 412 Fence 注入",
        adrs=("ADR-0002", "ADR-0003"),
        fn=check_412_fence_and_hot_local_fallback,
    )
