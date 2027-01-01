"""共享后端、训练状态和本地 S3 服务，每个用例独立创建。"""

from __future__ import annotations

import pytest
import s3_stub

from storage.object import S3Config, S3Storage


@pytest.fixture
def s3_server():
    with s3_stub.start() as server:
        yield server


@pytest.fixture
def s3_config(s3_server) -> dict:
    return {
        "bucket": "ckpt",
        "prefix": "runs",
        "endpoint_url": s3_server.endpoint_url,
        "access_key_id": "test-key",
        "secret_access_key": "test-secret",
    }


@pytest.fixture
def make_storage(s3_config, request):
    """按需创建同一服务的不同客户端，退出时先关闭客户端再停服务。"""

    def create(**overrides):
        client = S3Storage(S3Config(**{**s3_config, **overrides}))
        request.addfinalizer(client.close)
        return client

    return create


@pytest.fixture
def storage(make_storage):
    return make_storage()


@pytest.fixture
def disk_full(monkeypatch):
    from storage.local import LocalStorage

    def fail_write(self, key, buffer):
        raise OSError("disk full")

    monkeypatch.setattr(LocalStorage, "write_view", fail_write)


@pytest.fixture(autouse=True)
def _fresh_backends():
    """每个用例都从默认 backend 注册表开始，避免相互污染。

    进程级 pinned 池也在这里关掉：它是真的常驻内存，跨用例留着会让「池复用了
    几次」这类断言互相干扰。
    """
    import api as ckpt  # noqa: PLC0415

    ckpt.reset_registry()
    ckpt.close_default_pool()
    yield
    ckpt.close_saver()
    ckpt.reset_registry()
    ckpt.close_default_pool()


@pytest.fixture
def state():
    """一份默认规模的伪训练状态（42 个张量，约 148 KB），仿真与上传用例共用。"""
    import sim  # noqa: PLC0415

    return sim.make_state(step=0)


@pytest.fixture
def dataset(tmp_path):
    """一份 tiny 规模的测试数据（含 optimizer 状态）。

    生成数据本身会走 ``save_local``（进而用到进程级 pinned 池），生成完就把它关掉：
    用例看到的池统计应当是干净的。
    """
    import make_data

    import api as ckpt  # noqa: PLC0415

    out = tmp_path / "ckpt"
    make_data.write_dataset(out, seed=1234, scale="tiny")
    ckpt.close_default_pool()
    return out
