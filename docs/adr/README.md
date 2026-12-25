# 架构决策记录（ADR）索引

本目录记录 ShardCkpt 在设计演进中的关键架构决策。每篇 ADR 解释「当时面临什么问题、做了什么选择、放弃了哪些备选方案以及带来了哪些收益与代价」，避免后续迭代无意中打破既定不变量。

## 状态定义

- **Proposed**：提案中，待评审拍板
- **Accepted**：已采纳并已在代码中落地
- **Superseded**：已被更新的 ADR 取代（正文保留并指向替代者）
- **Deprecated**：已废弃

## 新增 ADR 规范

1. 复制 [`template.md`](template.md) 并按四位顺序编号命名：`NNNN-short-kebab-title.md`。
2. 在下方索引表追加一行，并在关联设计文档顶部互链。
3. 重大架构变更（如新增持久化格式、更改一致性协议或通信拓扑）在 PR 中应附带对应 ADR。

---

## ADR 索引表

| 编号 | 决策主题 | 状态 | 关联设计文档 |
|---|---|---|---|
| [ADR-0001](0001-no-latest-pointer-and-three-tier-commits.md) | 取消 `latest` 指针并采用三层递增提交点（L1 / L2 / L3） | Accepted | [gc-and-retention.md](../design/gc-and-retention.md)、[recovery-and-coordination.md](../design/recovery-and-coordination.md) |
| [ADR-0002](0002-single-status-cas-and-generation-fencing.md) | 远端控制面收拢为单点 `step_N/STATUS` CAS 并强制条件写探针 | Accepted | [generation-and-fence.md](../design/generation-and-fence.md) |
| [ADR-0003](0003-lease-free-gc-and-hot-local-recovery-window.md) | 基于单调性与 CAS 代际的无租约 GC、三类保护集与本地热副本窗口 | Accepted | [gc-and-retention.md](../design/gc-and-retention.md) |
| [ADR-0004](0004-all-reduce-max-snapshot-gate.md) | 跨 rank 快照门闸采用单次 `all_reduce(MAX)` 统一裁决 | Accepted | [snapshot-gate.md](../design/snapshot-gate.md) |
| [ADR-0005](0005-three-tier-async-saver-and-memfd-dataplane.md) | 异步保存采用三层分离架构与 `memfd + SCM_RIGHTS` 零拷贝数据面 | Accepted | [save-async.md](../design/save-async.md) |
| [ADR-0006](0006-odirect-iouring-write-buffered-read-local-io.md) | 本地 IO 顺序写 `O_DIRECT + io_uring`、随机读 buffered 并保留纯 Python 回退 | Accepted | [local-io-and-integrity.md](../design/local-io-and-integrity.md) |
| [ADR-0007](0007-deferred-resharding-and-two-level-validation.md) | 分片原样落盘、恢复端延迟 Resharding 与两层覆盖校验 | Accepted | [planner-and-format.md](../design/planner-and-format.md) |
| [ADR-0008](0008-layered-crc32c-and-s3-crc32-integrity.md) | 双层互补数据校验：客户端分块 CRC-32C 与对象存储服务端 CRC32 | Accepted | [local-io-and-integrity.md](../design/local-io-and-integrity.md) |
| [ADR-0009](0009-run-id-isolation-and-monotonic-steps.md) | 轮次隔离（`run_id`）与单轮次内 `step` 严格单调递增 | Accepted | [recovery-and-coordination.md](../design/recovery-and-coordination.md)、[save-async.md](../design/save-async.md) |
| [ADR-0010](0010-deferred-index-merge-and-tail-promotion.md) | 远端总提交不聚合索引，推迟至恢复端合并并支持重启尾巴提升 | Accepted | [generation-and-fence.md](../design/generation-and-fence.md)、[recovery-and-coordination.md](../design/recovery-and-coordination.md) |
