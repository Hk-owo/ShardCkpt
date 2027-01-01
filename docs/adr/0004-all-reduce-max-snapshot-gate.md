# ADR-0004：跨 Rank 快照门闸采用单次 `all_reduce(MAX)` 统一裁决

- **状态**：Accepted
- **日期**：2026-11-14
- **关联文档**：[`docs/design/snapshot-gate.md`](../design/snapshot-gate.md)
- **关联代码**：`async_/machine.py`、`dist/__init__.py`、`saver/comm.py`

## 背景（Context）

当后台落盘慢于 checkpoint 触发间隔时，系统需要通过门闸决定本步是 `START`（开始快照）、`SKIP`（跳过以不阻塞训练）还是 `FORCE_WAIT`（连续跳过超限后阻塞训练直至前代完成）。若各 rank 仅看本地 pinned 池余量和在途代数做本地裁决：

1. 同一 step 可能出现 rank 0 `SKIP` 而 rank 1 `START`；
2. 一旦保存路径包含任何集合通信（如 `gathered` 规划、开代广播、协调归约），一边进一边不进就是永久死锁（Hang）；
3. 即使无通信，单边写出的分片永远凑不齐 L2，只会制造垃圾残片并使各 rank 的 `_skipped_streak` 发生永久漂移。

## 决策（Decision）

1. **枚举化本地阻塞原因并打包单 `int64`**：定义 `GateBlock`（`NONE=0 < NO_FREE_BLOCK=1 < INFLIGHT=2`），每 rank 将 `(kind << 32) | rank` 打包为单个 `int64`，在 `SnapshotManager.trigger()` 入口无条件执行一次 `all_reduce_max_int64`：
   - 高 32 位取最大值 ⇒ 全局唯一阻塞原因（严格 AND 语义：任一阻塞则全体阻塞）；
   - 低 32 位取最大值 ⇒ 确定性记录归因 rank，便于排障定位。
2. **`_skipped_streak` 写点收敛到集体通信同侧**：后台完成态只置位 `pending_clear`，下次 `trigger()` 入口统一推进，确保各 rank 的 `streak` 与 `FORCE_WAIT` 步调严格一致。
3. **`FORCE_WAIT` 重试循环留在 collective 内**：每次本地等待后必须重新进入一轮全局 `all_reduce(MAX)`，禁止本地自旋私自 `START`。
4. **Fail-Closed 拒绝降级**：归约超时直接抛 `CollectiveError` 全体一致放弃本次保存；`world_size > 1` 且 `collective=None` 时初始化即报 `ValueError`。

## 备选方案（Alternatives Considered）

- **各 rank 本地裁决后再做 barrier 对账**：各 rank 已经进入不同分支并分配了资源/启动了 D2H，barrier 只能事后发现不一致并触发复杂的回滚逻辑。
- **Gather 到 rank 0 决策再 Broadcast**：需要两跳通信，且 rank 0 成为单点瓶颈，排障时难以区分「rank 0 慢」还是「通信慢」。
- **纯全局步数时钟（零通信）**：无法感知单个节点的真实盘慢或 pinned 内存枯竭，进入保存路径后仍可能 OOM 或死锁。

## 后果与权衡（Consequences）

### 正向收益
- 仅需一次数字节的 `int64` 归约即可保证全集群裁决 100% 一致，无单点。
- 该归约载体天然支持后续扩展（C1 搭便车携带上传状态、M3 节点内汇总后跨节点树形归约）。

### 代价与风险
- 要求训练侧保证「哪些 step 触发保存」本身是全局一致的确定性调度，否则各 rank 无法同时进入 `trigger()`。

### 缓解措施 / 验证方式
- `tests/async_save/test_gate.py`（多线程 `ThreadedCollective` 用例）与 `tests/async_save/test_communication.py` 锁定裁决一致、`MachineStats` 各 rank 相等、重试归约与超时全员放弃。
