# 设备搬运、Pinned 内存池与跨 Rank 一致快照门闸设计

> 一句话：`async_/` 承接显存到锁页内存的异步搬运与每代快照状态机；`SnapshotManager.trigger()` 的门闸裁决必须由**一次跨 rank `all_reduce(MAX)`** 统一得出——任一 rank 报「开不了新一代」就**全体**一致地 `SKIP` / `FORCE_WAIT`，绝不允许任何 rank 单方面 `START`。

> 关联架构决策：[ADR-0004：跨 rank 快照门闸采用 `all_reduce(MAX)` 统一裁决](../adr/0004-all-reduce-max-snapshot-gate.md)

---

## 1. 模块组成（`async_/` 与 `dist/`）

| 组件 | 位置 | 职责 |
|---|---|---|
| `DeviceBackend` / `Tensor` | `async_/__init__.py` | 设备内存分配与 H2D / D2H 抽象；默认内置 `CpuBackend` 与 `MockCudaBackend`，真机通过 `register_backend("cuda", ...)` 接入 |
| `D2HStream` / `CopyHandle` | `async_/d2h.py` | 全项目唯一 D2H 拷贝通道；支持 `wait_stream`、异步提交与 `add_done_callback()`（供异步保存事件驱动发送 `SNAP`） |
| `PinnedBufferPool` / `default_pool()` | `async_/pinned.py` | 预分配、按 4096 对齐的常驻锁页内存池（默认块 8 MiB），同步路径跨 step 复用并自动 `trim()` 维持稳态单块；异步路径使用同协议的 `ShmPinnedPool` |
| `SnapshotManager` / `Snapshot` | `async_/machine.py` | 每代快照状态机、资源释放不变量与跨 rank 一致门闸 |
| `Collective` / `ThreadedCollective` | `dist/__init__.py` | 同步与协调路径的集体通信协议：`all_reduce_max_int64`、`all_gather_objects`、`scatter_objects`、`broadcast_object` |

---

## 2. 快照状态机（`async_/machine.py`）

```text
SNAPSHOTTING ──d2h_done()──> PERSISTING ──persist_ok()──> COMMITTING ──commit_ok()──> COMMITTED
      │                          │                           │
      └─fail()→ DROPPED          └───────fail()→ ABORTED <───┘
```

关键不变量：

1. **失败语义区分**：`SNAPSHOTTING` 阶段（尚未碰盘）失败进入 `DROPPED`，无需清理目录；写盘之后失败进入 `ABORTED`，触发残目录就地清理并 `mark_cleaned()`。
2. **精确一次归还**：租用的 pinned buffer 仅在进入三个终态（`COMMITTED` / `ABORTED` / `DROPPED`）时精确归还一次，杜绝泄漏或双重释放。
3. **非法转移即抛错**：任何跳跃或逆向状态转换立即抛 `CheckpointError`。

---

## 3. 为什么门闸必须跨 Rank 一致

若 `trigger()` 仅依据本地状态（本 rank 在途代数 `len(_active) >= max_inflight`、本地 `pool.has_free()`、本地 `_skipped_streak`）独立裁决，同一 step 就会出现「rank 0 `SKIP`、rank 1 `START`」，造成三层严重后果：

1. **集合通信永久死锁（Hang）**：保存路径只要包含任何 collective（如 `gathered` 规划、开代广播、协调归约），一边进一边不进就是结构性死锁。
2. **版本残缺与写放大浪费**：少数 rank 写了 `step_N/rank_i/`，但永远凑不齐全体 L2，产出大量待 GC 回收的无效残片。
3. **反压语义失真**：各 rank 的 `_skipped_streak` 各自漂移，`FORCE_WAIT` 在不同 step 触发，拖歪整体训练步调。

> 事后补 barrier 无法解决该问题：各 rank 在 barrier 之前已经走了不同分支并产生副作用，只能回滚。正确做法是在 `trigger()` 入口通过一次集体归约统一裁决。

### 前置约束

1. **保存点集合全局一致**：哪些 step 需要保存由训练调度确定性决定，门闸只裁决「这一步现在开不开得了」。
2. **`trigger()` 无条件同序调用**：每个保存点所有 rank 必须以相同顺序恰好调用一次，不可按本地条件跳过。

---

## 4. `all_reduce(MAX)` 统一裁决设计

### 4.1 枚举化本地阻塞原因并打包 `int64`

```python
class GateBlock(enum.IntEnum):        # 值即优先级，越大越「不可开」
    NONE = 0                          # 本地能开
    NO_FREE_BLOCK = 1                 # 池里没有可用块
    INFLIGHT = 2                      # 在途代数已达 max_inflight
```

每个 rank 将 `(kind << 32) | rank` 打包为单个 `int64`，执行一次 `all_reduce_max_int64`：
- **高位取最大** ⇒ 全局阻塞原因 = 优先级最高的本地阻塞原因（确定性，与 rank 顺序无关）；
- **低位取最大** ⇒ 同原因时确定性选中最大 rank 作为排障归因字段；
- 全局 `kind == NONE` ⇔ 所有 rank 都是 `NONE` ⇔ 全体 `START`（严格 AND 语义）。

### 4.2 纯函数裁决与 `streak` 一致性

```python
def decide(block: GateBlock, streak: int, force_after_skips: int) -> TriggerDecision:
    if block is GateBlock.NONE:
        return TriggerDecision.START
    if streak >= force_after_skips:
        return TriggerDecision.FORCE_WAIT
    return TriggerDecision.SKIP
```

- `_skipped_streak` 仅在 `trigger()` 入口统一推进写点：后台线程完成 `COMMITTED` 时仅设置 `pending_clear` 标志（`skipped_streak` 属性反映待清零状态），下一次 `trigger()` 入口在集体通信同侧正式清零，保证所有 rank 的 `streak` 演进严格同步。

### 4.3 `FORCE_WAIT` 重试循环必须在 Collective 内

```python
while True:
    trigger = manager.trigger(step, nbytes=n)      # 每轮重试都走一次全局归约
    if trigger.decision is not TriggerDecision.FORCE_WAIT:
        break
    manager.wait_local_idle()                      # 只等本地在途代释放
```

各 rank 本地等待耗时允许不同，但每轮重试的裁决都经由全体归约重新确认，杜绝先释放的 rank 抢跑进后续 collective 造成死锁。

### 4.4 通信失败 Fail-Closed

归约超时或参与方异常时，抛出 `CollectiveError`（或在 `api.save_local` 侧中止），**全体一致放弃本次保存**，绝不降级为本地判据或默认 `NONE`/`SKIP`。

---

## 5. 接口契约与多模式复用

- `GateCollective` 协议要求提供 `all_reduce_max_int64(values: list[int], *, timeout: float) -> list[int]`，直接与 `dist.Collective` 及异步 `saver/comm.py` 的节点树形归约对齐。
- `collective=None` 仅允许用于单 rank（等价 `SingleRankCollective`）；显式声明 `world_size > 1` 且 `collective=None` 时直接抛 `ValueError`，防止静默退化为多 rank 本地判据。
- 在阶段三提交协调（[`recovery-and-coordination.md`](recovery-and-coordination.md) C1）中，该全归约向量被扩宽，顺带搭便车交换各 rank 的在途上传状态；在异步保存（[`save-async.md`](save-async.md) M3）中，门闸信号通过节点级独立通信层（`GATE_REDUCE`）做本机汇总 + 跨节点树形归约。

---

## 6. 测试映射

| 覆盖内容 | 测试文件 |
|---|---|
| `D2HStream` 拷贝与异步回调 | `tests/async_save/test_d2h.py` |
| `PinnedBufferPool` 复用、扩容、反压与 `default_pool` | `tests/async_save/test_pinned.py`、`tests/async_save/test_default_pool.py` |
| `SnapshotManager` 状态转移与 buffer 精确一次归还 | `tests/async_save/test_machine.py` |
| 跨 rank 门闸一致性、`FORCE_WAIT` 重试归约、超时全员放弃 | `tests/async_save/test_gate.py` |
| `dist` 对象集合通信原语与超时 | `tests/async_save/test_dist_objects.py` |
