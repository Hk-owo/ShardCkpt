# ADR-0007：分片原样落盘、恢复端延迟 Resharding 与两层覆盖校验

- **状态**：Accepted
- **日期**：2026-11-10
- **关联文档**：[`docs/design/planner-and-format.md`](../design/planner-and-format.md)
- **关联代码**：`core/region.py`、`core/index.py`、`planner/save_plan.py`、`planner/load_plan.py`、`adapters/dtensor.py`

## 背景（Context）

分布式训练在长跑过程中常因机器扩容、节点故障降配或微调/评估切换而改变并行拓扑（如 TP 8 → TP 4 或 TP 16、DP 改变、ZeRO 展平分片等）。如果要求在保存时将各 rank 的分片重排成统一格式（如按全局行主序合并或单点汇聚成 safetensors）：

1. 高频保存路径将引入昂贵的跨卡通信、单节点内存/网卡瓶颈或大量细碎小 IO（例如列切分分片在全局行主序中会被切成数千段小块）；
2. ZeRO / FSDP1 等展平切分框架在保存时做规整也会额外增加机内通信延迟；
3. 另一方面，如果保存与索引格式直接绑定 PyTorch / Megatron 内部运行时结构，将丧失跨框架通用性，且无法在无 PyTorch/GPU 环境下进行高覆盖率单测。

## 决策（Decision）

1. **分片原样保存 + 恢复端延迟 Resharding**：
   - 保存端按各 rank 当前本地分片紧凑顺序落盘，在 `.metadata` 中记录每个分片的**布局无关全局坐标**（矩形 `Region(offsets, shape)` 或一维展平 `Interval(start, length)`）。
   - 将拓扑重切分成本推迟到低频的恢复端：由纯函数 `build_load_plan()` 按新目标布局与旧索引逐维求交，支持 `column_strategy="whole"`（整行块读再内存切片，减少 IO 次数）与 `"strided"`（逐行精确读），且**布局不变时自动退化为单段整读**。
2. **基于拓扑 FQN 哈希的无通信去重**：
   - Replicate 维度的多份相同副本不靠内容比对，而按 `zlib.crc32(fqn) % n_replicas` 确定唯一写者，将写入量按参数均摊到各副本，避免 DP rank 0 热点。
3. **两层覆盖校验与可选 `gathered` 规划**：
   - 单 rank 保存自检使用 `validate(complete=False)`（检查越界与 rank 内重叠）；
   - 全局合并后使用 `CheckpointIndex.validate(complete=True)`（检查全覆盖与文件内字节区间无重叠）；
   - 提供 `planner="gathered"` 模式（与 `local` 产出**逐字节相同**的布局），供需要在写盘前即发现跨 rank 拓扑/副本标注错误的场景使用。
4. **鸭子类型框架适配（不 `import torch`）**：
   - `adapters/dtensor.py` 仅读取约定属性（`placements`、`device_mesh`、`to_local()`、`shape`、`dtype`）完成多维 Mesh 到 `ShardSource` 的翻译，并对不支持的 `Partial` / `_StridedShard` 显式报错（fail-closed）。

## 备选方案（Alternatives Considered）

- **保存期在线规整为全局行主序或单点聚合为 safetensors**：将转换代价加在高频热路径（保存）上，且单节点吞吐无法随集群规模线性扩展。离线转换应作为独立后处理工具，而非训练热路径职责。
- **直接依赖 `torch.distributed.checkpoint` / `torch` 类型做适配**：使核心库强绑定 PyTorch 版本与运行时，削弱框架无关性与无 GPU 测试能力。

## 后果与权衡（Consequences）

### 正向收益
- 保存路径保持零重切分通信、最大顺序写吞吐，扩展性随节点数线性增长。
- 任意新拓扑（含非整除切分、ZeRO 一维展平区间）均可确定性恢复，并通过窗口化 staging 控制恢复期 CPU 内存峰值。
- 规划器与适配器均为纯函数，测试速度极快、零外部框架依赖。

### 代价与风险
- 跨列重切分（如 TP 8 → TP 16）采用 `whole` 策略时会产生有界读放大（例如 2×）；可通过 `LoadReport.amplification` 精确观测，或按需切换 `column_strategy="strided"`。
- `local` 规划模式下若调用方传错跨 rank 的 `n_replicas`，要到恢复端合并索引或改用 `gathered` 规划时才能发现。

### 缓解措施 / 验证方式
- `tests/planning/test_region.py`、`tests/planning/test_index.py`、`tests/planning/test_save_plan.py`、`tests/planning/test_save_gathered.py`、`tests/planning/test_load_plan.py`、`tests/planning/test_plan_roundtrip.py`、`tests/planning/test_dtensor_adapter.py` 与 `tests/sim/test_scale.py` 锁定所有几何与读放大不变量。
