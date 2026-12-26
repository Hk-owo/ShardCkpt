# ShardCkpt Agent 工作指引

本仓库是分布式训练分片 Checkpoint 系统（`core → planner → storage / commit / async_ / saver / adapters / dist → api.py` + C++ `io_uring`/`O_DIRECT` 原生扩展）。

## 1. 架构与依赖红线
- 主仓生产代码严格保持**零 `torch` 依赖**，SDK 隔离与分层单向依赖由 `tests/test_architecture_ast.py` 强制守护。
- 修改生产代码后必须通过：
  - `.venv/bin/python -m pytest`
  - `.venv/bin/python -m pytest -m arch -v`
  - `.venv/bin/python scripts/check_docs.py`（修改文档时）

## 2. 本地全链路正确性审查套件（`audit/`）
本仓库内置了一套**仅限本地运行**的重量级全链路正确性审计工具（见 [`audit/README.md`](audit/README.md)），使用独立的 `.venv-audit` 虚拟环境（含 `torch`、`hypothesis`、`moto[s3,server]`、`aiohttp`、`psutil`、`rich`、`xxhash`）：

- **何时运行**：改动 `core/`、`planner/`、`storage/`、`commit/`、`saver/`、`adapters/`、`src/`、`bindings/`，或用户要求做端到端正确性审查、故障/并发回归验证时。
- **运行命令**：
  ```bash
  # 快速全链路审查（S0–S5，适合改动后回归）
  .venv-audit/bin/python audit/verify_e2e.py --profile fast --json-report audit/report.json

  # 完整全量审查（更多 Hypothesis 迭代与长跑步数）
  .venv-audit/bin/python audit/verify_e2e.py --profile full --json-report audit/report.json

  # 按需只跑特定阶段（S0..S5）
  .venv-audit/bin/python audit/verify_e2e.py --stages S1,S3,S4
  ```
- **各阶段覆盖范围**：
  - `S0`：AST 架构守卫 + `ckpt_native` 绑定 + C++ `io_uring`/`O_DIRECT` **ASan+UBSan** 构建与 CTest
  - `S1`：`native` vs `python` 逐字节差分、`save_local` vs `save_async` 差分、`TP=1..5 × whole/strided` Resharding、全产物 1-bit 翻转与截断 fail-closed
  - `S2`：真实 `torch.distributed` (`gloo`) 4-rank 2D `DeviceMesh` 真 `DTensor` 对拍 + 真实 PyTorch 模型/优化器 3+3 续训位级等价
  - `S3`：`Hypothesis` 属性模糊测试 + `RuleBasedStateMachine`（单点 `STATUS` CAS + Fence + 无租约 GC + 有界保留 + `run_id` 隔离）
  - `S4`：真实本地 S3 (`moto`) + `aiohttp` 故障注入代理（Multipart 条件写、503 重试、线缆静默位翻转 CRC 定向重下与 fail-closed、CAS 412 Fence、热副本损坏自动回落）
  - `S5`：L2 尾巴提升 (`promote_remote_tails`) + 真 `SIGKILL` 半成品隔离 + 多卡异步三层分离长跑 `FD`/`memfd`/子进程/`PinnedBufferPool` 零泄漏审计
- **排查与约束**：
  - 任意检查失败时，现场（种子、堆栈、元数据快照）会自动打包到 `audit/failures/<timestamp>_<stage>_<case>/`，可直接用输出中的 `--seed` 命令复现。
  - **严禁**把 `audit/requirements-audit.txt` 中的重依赖（`torch`、`hypothesis`、`moto` 等）引入主仓 `requirements.txt` 或 `.venv`。
