# ShardCkpt 实现现状与演进路线图

本文档记录各模块的当前落地状态、已知边界以及下一阶段待建设能力，帮助维护者与评审者快速区分「已落地并有测试护航」与「占位/规划中」的范围。

---

## 1. 模块实现状态总览

| 模块 / 能力 | 落点 | 状态 | 说明与验证依据 |
|---|---|---|---|
| 核心数据结构与索引 | `core/` | ✅ 已落地 | `Region`、`Interval`、`CheckpointIndex` v1、两层覆盖校验（`test_region.py`、`test_index.py`） |
| 读写规划器 | `planner/` | ✅ 已落地 | `local` / `gathered` 保存计划、去重对齐、求交合并、列切分策略、窗口化（`test_save_plan.py`、`test_save_gathered.py`、`test_load_plan.py`、`test_plan_roundtrip.py`） |
| C++ 本地 IO 内核与绑定 | `include/`、`src/`、`bindings/`、`native/` | ✅ 已落地 | `io_uring` RAII、`O_DIRECT` 顺序写、buffered 批量读、`AlignedView`、`pybind11`（`tests/cpp/local_file_test.cpp`、`test_native.py`） |
| 本地读写与分块 CRC-32C | `storage/local*.py`、`storage/checksum.py`、`storage/crc_io.py`、`storage/recover.py` | ✅ 已落地 | 双引擎（`native` / `python`）、`google-crc32c` + 回退、扩读校验与小状态强制 CRC（`test_local_*.py`、`test_checksum.py`、`test_crc_*.py`） |
| 设备搬运、Pinned 池与一致门闸 | `async_/`、`dist/` | ✅ 已落地 | `CpuBackend` / `MockCudaBackend`、`D2HStream`、`PinnedBufferPool`、`SnapshotManager`、`all_reduce(MAX)` 门闸（`test_d2h.py`、`test_pinned.py`、`test_machine.py`、`test_gate.py`、`test_dist_objects.py`） |
| 异步三层分离保存 | `saver/`、`api.py` | ✅ M0–M3 已落地 | `memfd` + `SCM_RIGHTS`、纯 CPU 存储子进程、节点独立树形通信转发层、心跳熔断、实时作废广播、GC 三类保护集（`test_shm_probe.py`、`test_save_async_*.py`、`tests/sim/test_async_train_loop.py`） |
| S3 对象存储与代际 Fence | `storage/object.py`、`storage/upload.py`、`commit/generation.py` | ✅ 已落地 | 单点 `STATUS` v3 CAS、条件写 4 步探针、流式 multipart 条件写、CRC32 对象校验（`test_storage_object.py`、`test_conditional.py`、`test_generation.py`、`test_object_upload.py`） |
| 崩溃恢复与提交协调闭环 | `storage/upload.py`、`commit/coordinator.py`、`commit/local.py` | ✅ 已落地 | R1–R16b 恢复底座、`run_id` 轮次隔离、本地热副本与统一回退、C1–C4 协调闭环（`test_recovery_stage1.py`、`test_recovery_stage2.py`、`test_coordination_stage3.py`） |
| 无租约 GC 与有界保留 | `commit/gc.py` | ✅ 已落地 | 残片判据、三类动态保护集、`keep_local` 热副本窗口、`keep` 远端保留、R4 锁文件清理、R16a 过期 MPU 中止（`test_gc.py`、`test_retention.py`、`test_local_recovery.py`） |
| DTensor / FSDP2 适配 | `adapters/dtensor.py` | ✅ 已落地 | 零 `torch` 依赖鸭子类型翻译 `Shard(dim)` / `Replicate()`（`test_dtensor_adapter.py`） |
| Megatron / Stateful 适配 | `adapters/megatron.py`、`adapters/stateful.py` | ⏳ 占位待实现 | 当前仅保留模块 docstring，尚未排期编码 |
| 分层存储与节点间副本 | `tiers/__init__.py` | ⏳ 占位待实现 | 当前仅保留模块 docstring，规划见下文 §3 |

---

## 2. 异步保存 M4 可选优化清单

以下项目在 [`design/save-async.md`](../design/save-async.md) 中明确归为 M4 可选演进项（相关扩展点已在 M1–M3 预留）：

1. **`drain_on_parent_death` 完整协议**：当前默认关闭（配置开关已预留），开启后需补齐目录占用锁协议，使训练进程意外退出时存储子进程可安全写完已收到的在途快照再退出。
2. **只读共享内存 + 存储侧分段写流（方案 4b）**：将 `memfd` 在存储进程侧收紧为只读映射，空隙零页与尾部 `blobs` 由存储侧在写盘流中分段追加，进一步增强跨进程内存隔离。
3. **真机 `CudaBackend` 与 `cudaHostRegister` 实测**：在真实 CUDA 机器上实现 `DeviceBackend` 的 GPU 版本，实测 `memfd` + `cudaHostRegister(..., cudaHostRegisterMapped)` 与 `O_DIRECT` 的兼容性及 PCIe 带宽争用限速。
4. **大规模索引优化**：万级参数规模下，评估 `.metadata` 紧凑 JSON 序列化与 `CheckpointIndex.validate()` 的 $O(n)$ 区间扫线优化。

---

## 3. 中长期演进方向

### 3.1 框架适配层补齐
- **`adapters/megatron.py`**：支持 Pipeline Parallel（PP / 交错 VPP）局部层号 → 全局层号映射、Expert Parallel（EP）局部专家号 → 全局专家号映射、融合参数（如 `gate_up_proj` / `qkv_proj`）拆分与还原、以及 vocab padding 裁剪与加载补齐。
- **`adapters/stateful.py`**：将优化器整数下标 state dict 转换为与并行布局无关的 FQN 键（`optim.<FQN>.exp_avg` / `exp_avg_sq`），以及 dataloader 游标与 TP/DP 感知的 RNG 派生接口。

### 3.2 生产级通信后端
- 为 `dist/Collective` 提供基于 `torch.distributed`（Gloo CPU 进程组）的生产后端。
- 为 `saver/comm.py` 的 `NodeCommServer` 补齐多物理机部署下的连接保活、TLS/鉴权与大规模节点拓扑压测。

### 3.3 分层存储与节点间副本（`tiers/`）
- 在本地 NVMe 与远端对象存储之间引入**跨故障域节点间副本**，抵御单机损坏而无需每次回源 S3。
- 恢复端支持按「CPU 内存 → 本地 NVMe → 节点间副本 → 远端 S3」优先级动态拼装可恢复版本。

### 3.4 永久归档策略（每 M 步钉选）
- 当前远端有界保留仅支持滑动窗口（最近 `keep` 代，默认 3）。
- 后续通过独立的钉选清单或归档前缀支持「每 M 步永久保留一份」，满足长周期训练中延迟发现 loss spike 或数据污染后的远距离回滚需求。

### 3.5 测试与验证体系深化（见 [`tests/sim/README.md`](../../tests/sim/README.md)）
- 补齐 L0 契约测试层（`DeviceBackend` 参数化契约、写侧 `native` vs `python` 逐字节差分、真实 MinIO/SeaweedFS 的 `mark.s3_real` 契约）。
- 补充长跑 GC 仿真（验证目录数 / fd / 内存池随步数恒定）与真实磁盘满（`ENOSPC`）故障注入。
