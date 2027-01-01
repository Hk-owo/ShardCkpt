# 核心数据模型、读写规划器与框架适配设计

本文档覆盖 `core/`、`planner/` 与 `adapters/dtensor.py` 三层的设计规格，说明 ShardCkpt 如何在**不绑定训练并行框架、不引入保存期重切分通信**的前提下，实现多维分片保存与任意拓扑弹性恢复（Resharding）。

> 关联架构决策：[ADR-0007：分片原样保存与恢复端延迟 Resharding](../adr/0007-deferred-resharding-and-two-level-validation.md)

---

## 1. 核心数据模型（`core/`）

`core/` 是全项目最底层，零 IO、零通信、零深度学习框架依赖（仅使用 `numpy` 描述 dtype 字节宽度）。

### 1.1 异常层次（`core/__init__.py`）

所有业务异常继承自 `CheckpointError`，保证 C++ 绑定层、存储层与规划层的错误边界清晰：

- `PlanError`：计划构造、分片覆盖校验或拓扑不合法错误
- `FormatError`：`.metadata` / `COMMIT` / `STATUS` / `GENERATION` 解析或结构不变量破坏
- `ChecksumError`：块级 CRC-32C 或元数据摘要校验不匹配
- `InvalidTargetError`：恢复目标布局或目标张量描述非法
- `UnsupportedDeviceError`：未注册设备或真机 pinned 内存注册失败

### 1.2 几何抽象（`core/region.py`）

分片坐标统一用**全局张量坐标系**表达，支持两种覆盖形态：

1. **矩形区域 `Region(offsets, shape)`**：
   - 描述 N 维全局张量里的超矩形块（FSDP2、TP 行/列切分、DP 复制的自然形态）。
   - 核心运算：`contains()`、逐维求交 `intersect()`、按维度均匀切分 `split(shape, dim, index, count)`（余数分摊给前 `shape[dim] % count` 份，与 `torch.chunk` 严格一致）。
2. **一维展平区间 `Interval(start, length)`**：
   - 描述按行主序展平后的 `[start, start + length)` 连续元素段，用于 ZeRO-1/2/3、FSDP1、Megatron distributed optimizer 的「保存零通信」路径。
   - 通过 `flatten_slice(global_shape, interval)` 无损拆分为一组互不相交、行主序连续的 `Region` 矩形块，供覆盖校验与恢复端求交复用。

### 1.3 索引结构与 `.metadata` 格式（`core/index.py`）

`CheckpointIndex`（`FORMAT_VERSION = 1`）是单 rank 或全局合并后的分片目录：

```json
{
  "format_version": 1,
  "step": 12000,
  "saved_layout": {"dp": 2, "tp": 4},
  "tensors": {
    "model.layers.5.attn.q_proj.weight": {
      "global_shape": [4096, 4096],
      "dtype": "f32",
      "shards": [
        {
          "offsets": [0, 1024],
          "shape": [4096, 1024],
          "file": "__1_0.distcp",
          "byte_offset": 0,
          "length": 16777216,
          "crc_chunk_bytes": 1048576,
          "crc32c_chunks": ["a1b2c3d4", "..."]
        }
      ]
    }
  },
  "bytes": {
    "rng/rank_1": {
      "file": "__1_0.distcp",
      "byte_offset": 16777216,
      "length": 64,
      "crc_chunk_bytes": 64,
      "crc32c_chunks": ["12345678"]
    }
  }
}
```

#### 安全与结构校验规则

- **相对路径门禁**：`_check_key()` 拒绝空串、绝对路径、`.` 与 `..` 路径穿越段。
- **版本门禁**：读到 `format_version != 1` 直接报 `FormatError`，不按旧规则猜测。
- **两层覆盖校验**：
  - `TensorMeta.validate(complete=False)`（单 rank 保存自检）：校验分片均在 `global_shape` 内、本 rank 内部两两不重叠、分片 `length == numel * itemsize`、块 CRC 数量等于 `ceil(length / crc_chunk_bytes)` 且每块为 8 位十六进制。
  - `CheckpointIndex.validate(complete=True)`（跨 rank 合并后校验）：额外校验每个张量所有分片之和精确覆盖全局 `numel`，且同一文件内不同分片/小状态的 `[byte_offset, byte_offset + length)` 字节区间两两不重叠。

---

## 2. 保存计划（`planner/save_plan.py`）

保存计划是纯函数：输入本 rank 可见的 `ShardSource` 列表与 `blobs` 大小字典，输出确定性的 `SavePlan`。

### 2.1 拓扑去重与负载均衡

同一逻辑分片在 Replicate 维度（如纯 DP 或 HSDP 的复制维）存在 `n_replicas` 份完全相同的副本。ShardCkpt 不做内容哈希比对，而是直接按 FQN 确定唯一写者：

```python
writer_replica = zlib.crc32(fqn.encode("utf-8")) % n_replicas
```

- 仅当 `source.replica_index == writer_replica` 时进入 `plan.items` 落盘，其余副本进入 `plan.skipped`。
- **收益**：各副本写入量按 FQN 近似均匀分摊，避免全部集中到 DP rank 0 形成热点；且结果仅依赖 `(fqn, n_replicas)`，无需跨 rank 协商即可全局一致。
- 注意：`zlib.crc32` 在此处仅用于确定性哈希分桶，与存储数据校验（CRC-32C）无关。

### 2.2 布局排序与 4096 字节对齐

1. 待写分片按 `(fqn, start_element)` 确定性排序，写入单文件 `__<rank>_0.distcp`。
2. 每一项（张量分片及尾部 `blobs`）写入后，若非最后一项，按 `align`（默认 `DEFAULT_ALIGN = 4096`）补齐 `padding` 字节，使下一项起始偏移满足 `O_DIRECT` 块对齐约束；整体文件总长在落盘时按需对齐到块边界。
3. 空隙字节（`padding`）在写盘前由 host 落盘层清零（异步模式下由纯 CPU 存储进程完成），保证同步与异步落盘文件逐字节一致。

### 2.3 `local` vs `gathered` 两种规划模式

| 模式 | 工作方式 | 适用场景与校验能力 |
|---|---|---|
| `planner="local"`（默认） | 各 rank 本地独立调用 `build_save_plan()` | 零通信；依赖调用方保证跨 rank 的 `n_replicas` 与全局覆盖无误 |
| `planner="gathered"` | 同步路径由 rank 0 汇总全部 rank 的 `ShardSource` 调用 `plan_ranks()` 统一去重与全局校验后 `scatter_objects` 分发；异步 M3 路径由节点通信层 `PLAN_AUDIT` 树形逐层预去重合并并仅广播确认指纹 | 落盘布局与 `local` **逐字节相同**，但在写盘前即可捕获单 rank 看不到的跨 rank 副本标注错误、分片重叠或覆盖缺口 |

---

## 3. 读取计划与 Resharding（`planner/load_plan.py`、`planner/targets.py`）

恢复端支持在任意新拓扑下按需加载张量子集，整个流程为纯几何计算：

### 3.1 目标区域构造（`targets_for_layout`）

根据恢复侧传入的 `(tp, tp_rank, shard_dims)` 与索引中的 `global_shape` / `dtype`：
- 在 `shard_dims` 中声明了切分维度的张量 → `TargetTensor.for_shard(..., dim=d, index=tp_rank, count=tp)`；
- 其余张量 → `TargetTensor.whole(...)`。

### 3.2 逐维求交与列切分策略

对每个 `TargetTensor`，遍历旧索引中该张量的所有 `ShardMeta`（矩形直接求交，展平分片先经 `flatten_slice` 拆为矩形再求交），生成 `ReadItem`（文件偏移、读长）与 `CopySpan`（读块内源矩形 → 目标张量目的矩形）：

| 场景 | 策略 | 行为与权衡 |
|---|---|---|
| 连续行块或整分片 | `contiguous` | 直接生成单段连续读；**拓扑不变时自动退化为整读原文件，无需单独快路径** |
| 行主序下的列子集（如 TP 8 → TP 16） | `column_strategy="whole"`（默认） | 整读覆盖所需行的完整行块，在内存里按 `CopySpan` 切片；用有界读放大换取最少 IO 次数 |
| 行主序下的列子集 | `column_strategy="strided"` | 按行生成精确读请求，读放大恒为 `1.0`，适合极稀疏子集或高随机 IOPS 介质 |

### 3.3 请求合并、覆盖校验与窗口化

1. **相邻合并**：同一文件内首尾相接且连续的 `ReadItem` 合并为单次读请求，减少系统调用与对象存储请求数。
2. **覆盖校验**：`strict=True` 下严格校验每个目标张量被拷贝填充的元素数等于目标 `numel`，缺失键或覆盖不全直接抛 `PlanError`。
3. **内存窗口化（`LoadPlan.windows(budget_bytes)`）**：将读请求按 `budget_bytes` 切分为多个顺序执行窗口，使恢复侧 CPU staging buffer 峰值内存严格受控，与单卡模型总大小解耦。

---

## 4. 框架适配层：`adapters/dtensor.py`

`adapters/dtensor.py` 负责将 FSDP2 / PyTorch `DTensor`（及普通张量）混合状态字典翻译为 `(ShardSource, local_tensor)` 列表（`describe_state()`）。

### 4.1 零框架依赖的鸭子类型设计

适配器**绝不 `import torch`**，而是通过约定属性读取分片语义：
- 张量：`placements`、`device_mesh`、`to_local()`、`shape`、`dtype`
- `device_mesh`：`shape`、`get_coordinate()`
- `placement`：按类名识别 `Replicate`、`Shard`（读 `.dim`）、`Partial`、`_StridedShard`

这使得真实 `torch.distributed.tensor.DTensor` 与无 GPU 环境下的纯 Python 测试 stub 走**完全相同的代码路径**。

### 4.2 多维 Mesh 翻译规则

遍历 `(mesh_dim_size, mesh_coord, placement)`：
- **`Shard(dim)`**：在当前累计局部 `Region` 上再次沿 `dim` 调用 `core.region.split()` 缩小区间（支持同一维度或不同维度嵌套切分）。
- **`Replicate()`**：累乘 `n_replicas *= mesh_dim_size`，按混合基数更新 `replica_index = replica_index * mesh_dim_size + mesh_coord`，确保每个副本组合获得唯一连续编号。
- **`Partial` / `_StridedShard`**：立即抛 `DTensorAdapterError` 拒绝落盘——前者为未归约部分和，后者为非连续交错切分，强行落盘都会导致静默数据错位。
- **形状核验**：翻译完成后断言最终 `region.shape == tuple(local.shape)`，防止运行时切分规则漂移。

---

## 5. 测试映射

| 覆盖内容 | 测试文件 |
|---|---|
| `Region` / `Interval` / `flatten_slice` / `split` | `tests/planning/test_region.py` |
| `CheckpointIndex` 序列化、安全 key、两层覆盖校验 | `tests/planning/test_index.py` |
| `SavePlan` 去重、对齐、`local` 与 `gathered` 布局等价性 | `tests/planning/test_save_plan.py`、`tests/planning/test_plan_ranks.py`、`tests/planning/test_save_gathered.py` |
| `LoadPlan` 求交、合并、`whole`/`strided`、窗口化、端到端 Resharding | `tests/planning/test_load_plan.py`、`tests/planning/test_plan_roundtrip.py` |
| `DTensor` 鸭子类型多维 Mesh 翻译与错误边界 | `tests/planning/test_dtensor_adapter.py` |
