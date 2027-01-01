# ShardCkpt 本地全链路正确性审查验证套件 (`audit/`)

本目录是**仅限本地运行**的重量级全链路正确性审查工具，使用独立虚拟环境 `.venv-audit`（含 `torch`、`hypothesis`、`moto[s3,server]`、`aiohttp`、`psutil`、`rich`、`xxhash`），完全不污染主仓的零 `torch` / 轻依赖约束，也不会被默认 `pytest` 收集。

## 审查阶段与覆盖不变量

| 阶段 | 模块 | 核心验证手段 | 对应 ADR |
|---|---|---|---|
| **S0** | `stages/s0_static_native.py` | AST 架构守卫 + `ckpt_native` 绑定校验 + C++ `io_uring`/`O_DIRECT` **ASan+UBSan** 独立构建与测试 | ADR-0001/0005/0006/0008 |
| **S1** | `stages/s1_differential.py` | `native` vs `python` 逐字节差分、`save_local` vs `save_async` 差分、`TP=1..5 × whole/split` 非整除 Resharding 矩阵、全产物 1-bit 翻转与截断 fail-closed 矩阵 | ADR-0001/0005/0006/0007/0008 |
| **S2** | `stages/s2_torch_oracle.py` | 真实 `torch.distributed` (`gloo`) 4-rank 2D `DeviceMesh(dp=2,tp=2)` 真 `DTensor`（`Shard`/`Replicate` × `f32`/`f16`/`bf16`）端到端对拍 + 真实 PyTorch MLP+SGD(momentum) 3+3 续训位级等价 | ADR-0001/0007/0008 |
| **S3** | `stages/s3_hypothesis_fuzz.py` | `Hypothesis` 随机维度/dtype/TP 属性模糊测试 + `RuleBasedStateMachine`（单点 `STATUS` CAS + 落后写者 fence + 无租约 GC + 有界保留 + `run_id` 隔离联合状态机） | ADR-0001/0002/0003/0007/0008/0009 |
| **S4** | `stages/s4_s3_fault_proxy.py` | 真实本地 S3 (`moto` HTTP) 契约验证 + `aiohttp` 可编程故障代理（Multipart 条件写、503 重试、线缆静默位翻转触发分块 CRC-32C 定向重下与 fail-closed、412 并发抢代 fence、热副本损坏自动回落远端） | ADR-0002/0003/0008 |
| **S5** | `stages/s5_async_chaos.py` | 全员 L2 尾巴合法提升 (`promote_remote_tails`) + 真实 `SIGKILL` 半成品隔离 + 多卡异步三层分离 (`AsyncSaver` + `NodeComm` + `memfd`) 长跑 GC 有界性与 `FD`/`memfd`/子进程/`PinnedBufferPool` 零泄漏审计 | ADR-0001/0003/0004/0005/0010 |

## 快速运行

```bash
# 完整全链路审查（推荐）
.venv-audit/bin/python audit/verify_e2e.py --profile full --json-report audit/report.json

# 快速审查（减少模糊迭代次数）
.venv-audit/bin/python audit/verify_e2e.py --profile fast

# 仅运行指定阶段
.venv-audit/bin/python audit/verify_e2e.py --stages S1,S2,S4

# 固定随机种子复现
.venv-audit/bin/python audit/verify_e2e.py --seed 20261226
```

任何检查项失败时，框架会自动将报错堆栈、种子、元数据与状态文件打包到 `audit/failures/<timestamp>_<stage>_<case>/` 以便复现排查。
