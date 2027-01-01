"""S2 独立真值 Oracle：真实 PyTorch + DTensor (gloo 2D mesh) + bf16/fp16 + 真实模型续训对拍。"""

from __future__ import annotations

import multiprocessing as mp
import os
import socket
from pathlib import Path
from typing import Any

import s3_stub
import torch
import torch.distributed as dist
import torch.nn as nn

import api as ckpt
from adapters.dtensor import describe_state
from async_ import Tensor, get_backend
from audit.framework import AuditContext
from core.metadata import Device
from storage.object import S3Config, S3Storage


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _torch_tensor_to_ckpt(name: str, t: torch.Tensor, dtype_str: str, device: str = "cpu") -> Tensor:
    """将真实 torch.Tensor（含 bfloat16）无损转为 ShardCkpt Tensor。"""
    contig = t.detach().cpu().contiguous()
    if contig.dtype == torch.bfloat16:
        raw = contig.view(torch.uint16).numpy().tobytes()
    else:
        raw = contig.numpy().tobytes()
    spec = Device.parse(device)
    backend = get_backend(spec)
    buf = backend.allocate(len(raw))
    backend.copy_h2d(buf, memoryview(raw))
    return Tensor(
        name=name,
        buffer=buf,
        device=spec,
        dtype=dtype_str,
        shape=tuple(int(d) for d in contig.shape),
        backend=backend,
    )


def _ckpt_tensor_to_torch(t: Tensor, torch_dtype: torch.dtype) -> torch.Tensor:
    arr = t.numpy()
    if torch_dtype == torch.bfloat16:
        return torch.from_numpy(arr.copy()).view(torch.bfloat16)
    return torch.from_numpy(arr.copy()).to(torch_dtype)


def _dtensor_worker(
    rank: int,
    world_size: int,
    port: int,
    endpoint_url: str,
    local_base: str,
    seed: int,
    result_queue: Any,
) -> None:
    """在真实 torch.distributed (gloo) 2D DeviceMesh (dp=2, tp=2) 中创建真 DTensor 并经 ShardCkpt 保存上传。"""
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    dist.init_process_group("gloo", rank=rank, world_size=world_size)
    try:
        from torch.distributed.device_mesh import init_device_mesh
        from torch.distributed.tensor import Replicate, Shard, distribute_tensor

        mesh = init_device_mesh("cpu", (2, 2), mesh_dim_names=("dp", "tp"))

        # 所有 rank 使用相同 seed 构造相同的全局真值权重
        gen = torch.Generator().manual_seed(seed)
        global_state = {
            "tok_embeddings.weight": torch.randn((32, 45), generator=gen, dtype=torch.float32),
            "layers.0.wq.weight": torch.randn((48, 36), generator=gen, dtype=torch.bfloat16),
            "layers.0.wk.weight": torch.randn((36, 48), generator=gen, dtype=torch.float16),
            "layers.0.norm.weight": torch.randn((48,), generator=gen, dtype=torch.float32),
        }

        dtensor_state = {
            "tok_embeddings.weight": distribute_tensor(
                global_state["tok_embeddings.weight"], mesh, [Replicate(), Shard(1)]
            ),
            "layers.0.wq.weight": distribute_tensor(
                global_state["layers.0.wq.weight"], mesh, [Shard(0), Shard(1)]
            ),
            "layers.0.wk.weight": distribute_tensor(
                global_state["layers.0.wk.weight"], mesh, [Replicate(), Shard(0)]
            ),
            "layers.0.norm.weight": distribute_tensor(
                global_state["layers.0.norm.weight"], mesh, [Replicate(), Replicate()]
            ),
        }

        shards = describe_state(dtensor_state)
        ckpt_tensors = {
            s.fqn: _torch_tensor_to_ckpt(s.fqn, s.local, s.source.dtype, device="cpu")
            for s in shards
        }
        sources = [s.source for s in shards]

        rank_root = Path(local_base) / f"rank_{rank}"
        ckpt.save_local(
            ckpt_tensors,
            rank_root,
            step=1,
            sources=sources,
            blobs={f"rng/rank_{rank}": f"torch-rank-{rank}".encode()},
            layout={"dp": 2, "tp": 2},
            rank=rank,
        )

        # 通过 gloo 广播 rank 0 的 generation
        storage = S3Storage(
            S3Config(
                bucket="ckpt",
                prefix="torch_dtensor",
                endpoint_url=endpoint_url,
                access_key_id="k",
                secret_access_key="s",
            )
        )
        try:
            if rank == 0:
                gen_obj = ckpt.begin_upload(storage, step=1, ranks=list(range(world_size)))
                gen_id_box = [gen_obj.id]
            else:
                gen_id_box = [""]
            dist.broadcast_object_list(gen_id_box, src=0)
            gen_id = gen_id_box[0]

            ckpt.upload_local(rank_root, storage, step=1, rank=rank, generation=gen_id)
            dist.barrier()

            if rank == 0:
                ckpt.finalize_upload(
                    storage,
                    step=1,
                    ranks=list(range(world_size)),
                    generation=gen_id,
                    layout={"dp": 2, "tp": 2},
                )
                # 从对象存储整份恢复并与真实 torch 全局张量逐字节对拍
                restored = ckpt.load_object(storage, step=1, device="cpu")
                for name, orig in global_state.items():
                    got_t = _ckpt_tensor_to_torch(restored.tensors[name], orig.dtype)
                    if orig.dtype == torch.bfloat16:
                        assert torch.equal(got_t.view(torch.uint16), orig.view(torch.uint16)), (
                            f"bf16 位级不一致: {name}"
                        )
                    else:
                        assert torch.equal(got_t, orig), f"DTensor 恢复值不一致: {name}"
                assert len(restored.blobs) == world_size
                result_queue.put(("ok", sorted(global_state.keys())))
        finally:
            storage.close()
    except BaseException as exc:
        result_queue.put(("err", f"rank {rank}: {type(exc).__name__}: {exc}"))
        raise
    finally:
        dist.destroy_process_group()


class _TinyMLP(nn.Module):
    def __init__(self, d_in: int = 32, d_hid: int = 48, d_out: int = 16) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d_in, d_hid),
            nn.GELU(),
            nn.Linear(d_hid, d_out),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def run(ctx: AuditContext) -> None:
    ctx.console.print("\n[bold cyan]=== S2: 真实 PyTorch / DTensor 2D Mesh & 真实训练续训 Oracle 对拍 ===[/]")

    def check_real_dtensor_2d_mesh(case_dir: Path) -> dict[str, Any]:
        world_size = 4
        port = _free_port()
        mp_ctx = mp.get_context("spawn")
        with s3_stub.start() as server:
            q = mp_ctx.Queue()
            procs = [
                mp_ctx.Process(
                    target=_dtensor_worker,
                    args=(r, world_size, port, server.endpoint_url, str(case_dir), ctx.seed, q),
                )
                for r in range(world_size)
            ]
            try:
                for p in procs:
                    p.start()
                for p in procs:
                    p.join(timeout=60.0)
                    assert p.exitcode == 0, f"DTensor worker pid={p.pid} 异常退出 code={p.exitcode}"

                status, payload = q.get(timeout=5.0)
                assert status == "ok", f"DTensor 验证失败: {payload}"
                return {
                    "detail": f"4-rank 2D DeviceMesh(dp=2,tp=2) 真 DTensor (Shard/Replicate × f32/f16/bf16) 恢复逐位一致 ({len(payload)} tensors)"
                }

            finally:
                for p in procs:
                    if p.is_alive():
                        p.terminate()
                for p in procs:
                    if p.pid is not None:
                        p.join(timeout=5)
                        if p.is_alive():
                            p.kill()
                            p.join()
                    p.close()
                q.close()
                q.join_thread()

    ctx.run_check(
        stage="S2",
        name="真实 torch.distributed.tensor.DTensor 2D Mesh 全链路对拍",
        adrs=("ADR-0007", "ADR-0008"),
        fn=check_real_dtensor_2d_mesh,
    )

    def check_real_torch_training_resume(case_dir: Path) -> dict[str, Any]:
        torch.manual_seed(ctx.seed)
        xs = [torch.randn(8, 32) for _ in range(6)]
        ys = [torch.randn(8, 16) for _ in range(6)]
        loss_fn = nn.MSELoss()

        # 路径 A：一口气训 6 步
        torch.manual_seed(ctx.seed + 99)
        m_full = _TinyMLP()
        opt_full = torch.optim.SGD(m_full.parameters(), lr=0.05, momentum=0.9)
        losses_full: list[float] = []
        for i in range(6):
            opt_full.zero_grad()
            loss = loss_fn(m_full(xs[i]), ys[i])
            loss.backward()
            opt_full.step()
            losses_full.append(float(loss.item()))

        # 路径 B：训 3 步 -> ShardCkpt 保存(含权重+optimizer动量buffer) -> 销毁重建 -> 恢复续训 3 步
        torch.manual_seed(ctx.seed + 99)
        m_res = _TinyMLP()
        opt_res = torch.optim.SGD(m_res.parameters(), lr=0.05, momentum=0.9)
        losses_res: list[float] = []
        for i in range(3):
            opt_res.zero_grad()
            loss = loss_fn(m_res(xs[i]), ys[i])
            loss.backward()
            opt_res.step()
            losses_res.append(float(loss.item()))

        # 保存模型参数 + SGD momentum buffers
        save_tensors: dict[str, Tensor] = {}
        for k, v in m_res.state_dict().items():
            save_tensors[f"model.{k}"] = _torch_tensor_to_ckpt(f"model.{k}", v, "f32")
        for idx, param in enumerate(m_res.parameters()):
            mbuf = opt_res.state[param]["momentum_buffer"]
            save_tensors[f"opt.m.{idx}"] = _torch_tensor_to_ckpt(f"opt.m.{idx}", mbuf, "f32")

        local_root = case_dir / "ckpt"
        ckpt.save_local(save_tensors, local_root, step=3, layout={"tp": 1})

        # 全新模型与优化器从 checkpoint 恢复
        m_new = _TinyMLP()
        opt_new = torch.optim.SGD(m_new.parameters(), lr=0.05, momentum=0.9)
        loaded = ckpt.load_local(local_root, step=3, device="cpu")
        with torch.no_grad():
            new_sd = {
                k: _ckpt_tensor_to_torch(loaded.tensors[f"model.{k}"], v.dtype)
                for k, v in m_new.state_dict().items()
            }
            m_new.load_state_dict(new_sd)
            for idx, param in enumerate(m_new.parameters()):
                opt_new.state[param]["momentum_buffer"] = _ckpt_tensor_to_torch(
                    loaded.tensors[f"opt.m.{idx}"], param.dtype
                )

        for i in range(3, 6):
            opt_new.zero_grad()
            loss = loss_fn(m_new(xs[i]), ys[i])
            loss.backward()
            opt_new.step()
            losses_res.append(float(loss.item()))

        assert losses_res == losses_full, f"续训 loss 不一致: {losses_res} vs {losses_full}"
        for k in m_full.state_dict():
            assert torch.equal(m_new.state_dict()[k], m_full.state_dict()[k]), (
                f"续训参数位级不一致: {k}"
            )

        return {
            "detail": f"PyTorch MLP+SGD(momentum) 6 步连续 vs 3+3 续训 loss 与参数 100% 位级相等 (final_loss={losses_res[-1]:.6f})"
        }

    ctx.run_check(
        stage="S2",
        name="真实 PyTorch 模型+优化器 3+3 续训位级等价 Oracle",
        adrs=("ADR-0001", "ADR-0008"),
        fn=check_real_torch_training_resume,
    )
