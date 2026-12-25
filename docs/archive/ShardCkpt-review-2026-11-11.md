# ShardCkpt 完整度检查报告

- 仓库：github.com/Hk-owo/ShardCkpt
- 检查版本：`93d0ba7`（2026-11-11 20:06，「对象存储上传与本地暂存回收：三层提交点、上传完即回收、去掉 latest」）
- 检查环境：Linux 6.18 / ext4，Python + numpy + boto3，liburing + pybind11 编译 native

## 结论

主链路已闭环：本地写 → 本地读（含换 TP 重切）→ 每 rank 上传 → rank 0 list 门禁 → 从 S3 恢复 → GC，全部有测试覆盖。
但离「完整」还差：三个模块是空壳（`adapters/`、`dist/`、`tiers/`），`save_async` 未实现，且实测发现 2 个 bug。

## 测试结果

| 场景 | 结果 |
|---|---|
| 不编 native，pytest 全量 | 290 passed / 2 failed / 19 skipped |
| 编 native（ext4），ctest | 19 个用例中 10 个失败 |
| 编 native（ext4），pytest `test_native.py` | `test_write_file_multiple_chunks` 失败 |

## 已完成

- `core/`：区域、索引、`.metadata` 序列化与覆盖校验
- `planner/`：保存计划（去重、写者分配、4096 对齐）、读取计划（求交、合并、窗口化）、`targets_for_layout`
- `storage/`：fs / local（native O_DIRECT + Python 回退）/ object（boto3，multipart、UploadPartCopy）/ upload / recover
- `commit/`：本地 COMMIT、三层提交点、GC 判据纯函数 + 执行器 + 周期线程
- `async_/`：DeviceBackend 抽象、D2H、`D2HStream`、`PinnedBufferPool`、`SnapshotManager` 状态机
- C++：io_uring 封装、`LocalFile`（批量随机读、顺序写、原子 rename）、pybind11 绑定
- `tests/sim/`：伪训练 loop、多 rank、故障注入、规模仿真

## 未完成

| 项 | 现状 | 风险 |
|---|---|---|
| `adapters/dtensor.py` `megatron.py` `stateful.py` | 均为 1 行空文件 | **高**：README 目录树把 PP 层号、EP 专家号、融合参数、vocab padding 写成已有功能，面试被追问会露馅 |
| `dist/` | 只有 docstring；仿真里用 `merge_rank_versions` 旁路 | 中 |
| `tiers/` | 只有 docstring，已标「最后做」 | 低 |
| `save_async()` | `NotImplementedError` | 中 |
| 上传侧 | 无 attempt/epoch 隔离、无分块流式上传、无失败重试 | 中 |
| 真机 | 无 `CudaBackend`，cuda 由 mock 承载 | 低（已说明） |

## Bug

### 1. native 未构建时测试不 skip

README 说 C++ 绑定「未构建时自动 skip」，但 `tests/test_local_read.py` 中两条用例硬编码 `engine="native"`：

- `test_native_and_python_engines_agree`
- `test_small_budget_splits_windows_and_reuses_one_block`

未构建时直接 `ImportError`。

**修复**：用例开头 `pytest.importorskip("ckpt_native")`，或加与 `test_native.py` 相同的 skip 标记。

### 2. O_DIRECT 写不校验 buffer 地址对齐，测试依赖环境碰巧通过

**现象**：ext4 上 C++ 10/19 用例失败、`test_write_file_multiple_chunks` 失败，错误均为 `write: Invalid argument`（io_uring CQE 返回 EINVAL）。

**原因**：
- `LocalFile::WriteAt` 只检查 offset 和 length 对齐，不查 buffer 地址（README 也承认「buffer 地址目前没校验」）
- 测试传入的是 `std::vector<std::byte>` / Python `bytes`，地址不是 4096 对齐
- 复现：对非对齐 `bytes` 调 `write_file(..., direct_io=True)` 50 次，失败 50 次

**为什么作者本地能过**：C++ 测试把目录写死为 `/tmp/ckpt-local-test-XXXXXX`；若 `/tmp` 是 tmpfs，`DirectIoSupported` 探测为 false，全程走 buffered，问题被掩盖。

**修复**：
1. `WriteAt` 在 `direct_io` 下校验 `data.data()` 按 `alignment` 对齐，不满足返回带说明的 `kInvalidArgument`（或退化为拷进对齐 bounce buffer）
2. C++ / Python 测试统一用 `AlignedBuffer` / `native.aligned_view()` 构造数据
3. C++ 测试临时目录改读 `TMPDIR`，CI 里显式在 ext4/xfs 上跑一遍

## README 问题

- 「快照状态机」一节末尾写「pinned 池、独立 stream、后台进程还没实现」，但 `async_/pinned.py` 与 `D2HStream` 已实现，应只保留「后台进程」
- 目录树中 `adapters/` 的功能描述与实际空文件不符
- 「292 个用例」的说法需注明部分依赖 native 构建

## 建议优先级

1. 修 Bug 2（真实正确性问题，且是项目卖点 O_DIRECT 路径）
2. 修 Bug 1 + README 矛盾（成本低）
3. `adapters/` 二选一：实现最小 DTensor 版本，或在 README 标「计划中」
4. `save_async` + 上传重试（「训练不阻塞」是 checkpoint 系统核心叙事）
5. `dist/`、`tiers/` 按原计划后做
