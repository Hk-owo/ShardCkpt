"""可编程本地 HTTP S3 故障注入代理（aiohttp）+ 真实本地 S3 服务封装（moto / s3_stub）。

用途：
1. 挂在真实 S3（moto ThreadedMotoServer）或 s3_stub HTTP 服务前端；
2. 拦截任意 HTTP 请求并按规则注入：
   - 瞬态 HTTP 错误（500 / 503）
   - 模拟并发抢代（412 PreconditionFailed）
   - 连接中途断开（TCP reset / close）
   - GET 响应体静默位翻转（验证端到端 CRC-32C / S3 CRC32 校验与定向重下）
   - 记录完整请求审计日志（method / path / headers / status）供不变量断言
"""

from __future__ import annotations

import asyncio
import contextlib
import socket
import threading
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import aiohttp
from aiohttp import web


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


@dataclass
class FaultRule:
    """一条可编程故障注入规则。"""

    name: str
    predicate: Callable[[str, str, dict[str, str]], bool]
    action: str  # "status:503" | "status:412" | "corrupt_body_byte:0" | "drop_connection"
    max_triggers: int = 1
    triggered: int = 0

    def matches(self, method: str, path: str, headers: dict[str, str]) -> bool:
        if self.triggered >= self.max_triggers:
            return False
        return self.predicate(method, path, headers)


@dataclass
class RequestLog:
    method: str
    path: str
    query: str
    status: int
    injected_fault: str | None = None
    req_headers: dict[str, str] = field(default_factory=dict)


class FaultProxyServer:
    """运行在后台线程的 aiohttp 透明反向代理 + 故障注入器。"""

    def __init__(self, upstream_url: str) -> None:
        self.upstream_url = upstream_url.rstrip("/")
        self.port = _free_port()
        self.endpoint_url = f"http://127.0.0.1:{self.port}"
        self.rules: list[FaultRule] = []
        self.logs: list[RequestLog] = []
        self._lock = threading.Lock()
        self._loop: asyncio.AbstractEventLoop | None = None
        self._thread: threading.Thread | None = None
        self._ready = threading.Event()
        self._stop_event: asyncio.Event | None = None

    def add_rule(self, rule: FaultRule) -> FaultRule:
        with self._lock:
            self.rules.append(rule)
        return rule

    def clear_rules(self) -> None:
        with self._lock:
            self.rules.clear()

    def clear_logs(self) -> None:
        with self._lock:
            self.logs.clear()

    def start(self) -> FaultProxyServer:
        self._thread = threading.Thread(target=self._run_thread, daemon=True)
        self._thread.start()
        if not self._ready.wait(timeout=10.0):
            raise RuntimeError("FaultProxyServer failed to start within 10s")
        return self

    def stop(self) -> None:
        if self._loop is not None and self._stop_event is not None:
            self._loop.call_soon_threadsafe(self._stop_event.set)
        if self._thread is not None:
            self._thread.join(timeout=5.0)

    def __enter__(self) -> FaultProxyServer:
        return self.start()

    def __exit__(self, *_exc: Any) -> None:
        self.stop()

    def _run_thread(self) -> None:
        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)
        self._loop = loop
        self._stop_event = asyncio.Event()
        try:
            loop.run_until_complete(self._serve())
        finally:
            loop.close()

    async def _serve(self) -> None:
        session = aiohttp.ClientSession(auto_decompress=False)
        app = web.Application(client_max_size=256 * 1024 * 1024)
        app.router.add_route("*", "/{tail:.*}", lambda req: self._handle(req, session))
        runner = web.AppRunner(app, access_log=None)
        await runner.setup()
        site = web.TCPSite(runner, "127.0.0.1", self.port)
        await site.start()
        self._ready.set()
        assert self._stop_event is not None
        await self._stop_event.wait()
        await runner.cleanup()
        await session.close()

    async def _handle(
        self, request: web.Request, session: aiohttp.ClientSession
    ) -> web.StreamResponse:
        method = request.method
        path = request.path
        query = request.query_string
        req_headers = {k: v for k, v in request.headers.items() if k.lower() != "host"}

        matched_rule: FaultRule | None = None
        with self._lock:
            for rule in self.rules:
                if rule.matches(method, path, req_headers):
                    rule.triggered += 1
                    matched_rule = rule
                    break

        if matched_rule is not None and matched_rule.action.startswith("status:"):
            code = int(matched_rule.action.split(":", 1)[1])
            xml_code = (
                "PreconditionFailed" if code == 412 else "ServiceUnavailable"
            )
            body = (
                f'<?xml version="1.0" encoding="UTF-8"?>'
                f"<Error><Code>{xml_code}</Code><Message>Injected {code}</Message></Error>"
            ).encode()
            with self._lock:
                self.logs.append(
                    RequestLog(
                        method=method,
                        path=path,
                        query=query,
                        status=code,
                        injected_fault=matched_rule.name,
                        req_headers=dict(req_headers),
                    )
                )
            return web.Response(status=code, body=body, content_type="application/xml")

        if matched_rule is not None and matched_rule.action == "drop_connection":
            with self._lock:
                self.logs.append(
                    RequestLog(
                        method=method,
                        path=path,
                        query=query,
                        status=0,
                        injected_fault=matched_rule.name,
                        req_headers=dict(req_headers),
                    )
                )
            if request.transport is not None:
                request.transport.close()
            raise web.HTTPInternalServerError(text="connection dropped")

        req_body = await request.read()
        target_url = f"{self.upstream_url}{request.raw_path}"
        async with session.request(
            method,
            target_url,
            headers=req_headers,
            data=req_body,
            allow_redirects=False,
        ) as resp:
            resp_body = bytearray(await resp.read())
            resp_headers = {
                k: v
                for k, v in resp.headers.items()
                if k.lower() not in ("transfer-encoding", "connection")
                and (method == "HEAD" or k.lower() != "content-length")
            }

            injected: str | None = None
            if (
                matched_rule is not None
                and matched_rule.action.startswith("corrupt_body_byte:")
                and resp.status in (200, 206)
                and len(resp_body) > 0
            ):
                parts = matched_rule.action.split(":")
                offset = int(parts[1])
                idx = offset % len(resp_body)
                resp_body[idx] ^= 0xFF
                # 移除上游 checksum 头，专门测试客户端本地分块 CRC-32C 兜底（若保留则会先被 botocore 拦截）
                if "strip_s3_crc" in parts[2:]:
                    for k in list(resp_headers):
                        if k.lower().startswith("x-amz-checksum-"):
                            resp_headers.pop(k, None)
                injected = matched_rule.name

            with self._lock:
                self.logs.append(
                    RequestLog(
                        method=method,
                        path=path,
                        query=query,
                        status=resp.status,
                        injected_fault=injected,
                        req_headers=dict(req_headers),
                    )
                )
            return web.Response(
                status=resp.status,
                headers=resp_headers,
                body=bytes(resp_body),
            )


@contextlib.contextmanager
def start_moto_s3(bucket: str = "ckpt"):
    """启动真实本地 moto S3 HTTP 服务并创建 bucket。"""
    import boto3
    from moto.server import ThreadedMotoServer

    port = _free_port()
    server = ThreadedMotoServer(ip_address="127.0.0.1", port=port, verbose=False)
    server.start()
    endpoint = f"http://127.0.0.1:{port}"
    try:
        client = boto3.client(
            "s3",
            endpoint_url=endpoint,
            aws_access_key_id="testing",
            aws_secret_access_key="testing",
            region_name="us-east-1",
        )
        client.create_bucket(Bucket=bucket)
        yield endpoint
    finally:
        server.stop()
