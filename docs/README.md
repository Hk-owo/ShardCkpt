# ShardCkpt 文档中心

本目录维护 ShardCkpt 的系统架构、核心子系统设计规格、架构决策记录（ADR）以及历史归档。所有设计文档均以当前仓库代码实现为准并随代码演进同步更新。

---

## 目录结构

```text
docs/
├── README.md                                  文档总索引与导航
├── architecture/                              总体架构与路线图
│   ├── overview.md                            系统总体架构、分层依赖、存储格式与端到端流程
│   └── roadmap.md                             当前实现状态、待办模块与演进路线
├── design/                                    子系统详细设计规格（全部对齐当前实现）
│   ├── planner-and-format.md                  核心数据模型、.metadata 格式、读写计划与 DTensor 适配
│   ├── local-io-and-integrity.md              C++ io_uring / O_DIRECT 内核、pybind11 绑定与双层 CRC 校验
│   ├── snapshot-gate.md                       设备搬运、Pinned 池、快照状态机与跨 rank 一致门闸
│   ├── save-async.md                          异步保存三层分离架构（训练 / 存储 / 节点通信层）
│   ├── generation-and-fence.md                S3 代际隔离、单点 STATUS v3 CAS 协议与端点探针
│   ├── gc-and-retention.md                    无租约 GC、三类动态保护集、本地热副本与远端有界保留
│   └── recovery-and-coordination.md           崩溃恢复闭环（R1–R16b）、轮次隔离与提交协调监控（C1–C4）
├── adr/                                       架构决策记录（Architecture Decision Records）
│   ├── README.md                              ADR 索引与编写规范
│   ├── template.md                            ADR 标准模板
│   ├── 0001-no-latest-pointer-and-three-tier-commits.md
│   ├── 0002-single-status-cas-and-generation-fencing.md
│   ├── 0003-lease-free-gc-and-hot-local-recovery-window.md
│   ├── 0004-all-reduce-max-snapshot-gate.md
│   ├── 0005-three-tier-async-saver-and-memfd-dataplane.md
│   ├── 0006-odirect-iouring-write-buffered-read-local-io.md
│   ├── 0007-deferred-resharding-and-two-level-validation.md
│   ├── 0008-layered-crc32c-and-s3-crc32-integrity.md
│   ├── 0009-run-id-isolation-and-monotonic-steps.md
│   └── 0010-deferred-index-merge-and-tail-promotion.md
└── archive/                                   历史评审快照（只读归档）
    └── ShardCkpt-review-2026-11-11.md         早期阶段完整度检查快照（93d0ba7）
```

---

## 推荐阅读路径

- **首次了解项目**：先看根目录 [`README.md`](../README.md) → [`architecture/overview.md`](architecture/overview.md) → [`adr/README.md`](adr/README.md)。
- **理解本地保存与 Resharding**：[`design/planner-and-format.md`](design/planner-and-format.md) → [`design/local-io-and-integrity.md`](design/local-io-and-integrity.md)。
- **理解异步不阻塞训练**：[`design/snapshot-gate.md`](design/snapshot-gate.md) → [`design/save-async.md`](design/save-async.md)。
- **理解远端一致性、故障恢复与空间回收**：[`design/generation-and-fence.md`](design/generation-and-fence.md) → [`design/recovery-and-coordination.md`](design/recovery-and-coordination.md) → [`design/gc-and-retention.md`](design/gc-and-retention.md)。
- **了解未实现能力与后续规划**：[`architecture/roadmap.md`](architecture/roadmap.md)。

---

## 设计文档总览

| 文档 | 覆盖代码模块 | 状态 | 关联 ADR |
|---|---|---|---|
| [architecture/overview.md](architecture/overview.md) | 全局分层、`api.py`、存储格式 | ✅ 现行有效 | 全部 |
| [architecture/roadmap.md](architecture/roadmap.md) | `adapters/megatron.py`、`adapters/stateful.py`、`tiers/`、M4 | 📌 演进跟踪 | — |
| [design/planner-and-format.md](design/planner-and-format.md) | `core/`、`planner/`、`adapters/dtensor.py` | ✅ 已落地 | [ADR-0007](adr/0007-deferred-resharding-and-two-level-validation.md) |
| [design/local-io-and-integrity.md](design/local-io-and-integrity.md) | `include/`、`src/`、`bindings/`、`native/`、`storage/local*.py`、`storage/checksum.py`、`storage/crc_io.py` | ✅ 已落地 | [ADR-0006](adr/0006-odirect-iouring-write-buffered-read-local-io.md)、[ADR-0008](adr/0008-layered-crc32c-and-s3-crc32-integrity.md) |
| [design/snapshot-gate.md](design/snapshot-gate.md) | `async_/`、`dist/` | ✅ 已落地 | [ADR-0004](adr/0004-all-reduce-max-snapshot-gate.md) |
| [design/save-async.md](design/save-async.md) | `saver/`、`api.py`（`start_saver`/`save_async`/`close_saver`） | ✅ M0–M3 已落地（M4 可选） | [ADR-0005](adr/0005-three-tier-async-saver-and-memfd-dataplane.md)、[ADR-0009](adr/0009-run-id-isolation-and-monotonic-steps.md) |
| [design/generation-and-fence.md](design/generation-and-fence.md) | `commit/generation.py`、`storage/object.py`、`storage/upload.py` | ✅ 已落地 | [ADR-0002](adr/0002-single-status-cas-and-generation-fencing.md)、[ADR-0010](adr/0010-deferred-index-merge-and-tail-promotion.md) |
| [design/gc-and-retention.md](design/gc-and-retention.md) | `commit/gc.py`、`api.gc_local`、`api.retain_remote_versions` | ✅ 已落地 | [ADR-0001](adr/0001-no-latest-pointer-and-three-tier-commits.md)、[ADR-0003](adr/0003-lease-free-gc-and-hot-local-recovery-window.md) |
| [design/recovery-and-coordination.md](design/recovery-and-coordination.md) | `storage/recover.py`、`storage/upload.py`、`commit/coordinator.py`、`commit/local.py` | ✅ 已落地 | [ADR-0001](adr/0001-no-latest-pointer-and-three-tier-commits.md)、[ADR-0009](adr/0009-run-id-isolation-and-monotonic-steps.md)、[ADR-0010](adr/0010-deferred-index-merge-and-tail-promotion.md) |

---

## 其他相关文档

- [`tests/sim/README.md`](../tests/sim/README.md)：仿真测试分层方案、覆盖矩阵与待补全清单
- [`tests/fixtures/README.md`](../tests/fixtures/README.md)：确定性测试数据生成器 `make_data.py` 使用说明
- [`archive/ShardCkpt-review-2026-11-11.md`](archive/ShardCkpt-review-2026-11-11.md)：早期阶段完整度检查快照（历史参考）
