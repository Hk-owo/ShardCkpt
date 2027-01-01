"""跨模块共用的测试数据和轮询工具。"""

from __future__ import annotations

import time

import numpy as np
import sim

from async_ import Tensor, get_backend
from core.metadata import CPU


def cpu_tensor(name: str, array: np.ndarray) -> Tensor:
    assert array.dtype == np.float32, "cpu_tensor 只接受 f32 测试数据"
    backend = get_backend(CPU)
    payload = np.ascontiguousarray(array).tobytes()
    buffer = backend.allocate(len(payload))
    backend.copy_h2d(buffer, memoryview(payload))
    return Tensor(
        name=name,
        buffer=buffer,
        device=CPU,
        dtype="f32",
        shape=array.shape,
        backend=backend,
    )


def wait_until(predicate, *, timeout: float = 10.0, interval: float = 0.02) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return True
        time.sleep(interval)
    return False


def tensors_and_sources(state: sim.TrainingState, *, rank: int, tp: int):
    dims = sim.column_dims(state)
    tensors = sim.tensors_for_rank(state, rank=rank, tp=tp, dims=dims, device="cpu")
    sources = sim.sources_for_rank(state, rank=rank, tp=tp, dims=dims)
    return tensors, sources
