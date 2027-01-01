# 测试指南

在仓库根目录运行 `.venv/bin/python -m pytest`。只验证一个模块时，在命令后加目录或文件路径。默认包含仿真和架构检查，规模测试单独运行。

| 目录 | 验证内容 |
| --- | --- |
| [planning](planning/) | 区域、索引、DTensor 适配、分片规划和跨布局读回 |
| [io](io/) | CRC、原生绑定、本地写读、S3 条件请求及分段传输 |
| [commit](commit/) | 上传、协调、代际隔离、保留和回收。GC 决策见 [test_gc_plan.py](commit/test_gc_plan.py)，执行和竞态见 [test_gc.py](commit/test_gc.py) |
| [recovery](recovery/) | 下载完整性、本地副本回退、多 rank 恢复与轮次隔离 |
| [async_save](async_save/) | 缓冲池、快照门闸、跨进程通信与故障恢复 |
| [sim](sim/README.md) | 训练循环、故障注入和规模测试 |
| [cpp](cpp/) | 原生 C++ 测试，按[仓库运行说明](../README.md#运行测试)执行 CTest |

```bash
.venv/bin/python -m pytest tests/planning tests/io/test_checksum.py
.venv/bin/python -m pytest tests/commit tests/recovery
.venv/bin/python -m pytest -m arch -v
.venv/bin/python -m pytest tests/sim -m workload -s
```

S3 用例在回环地址上启动短期 HTTP 服务，无需云账号。已构建原生扩展的环境需要允许 `io_uring`。真实 PyTorch、多进程故障和属性测试保留在独立的 [audit 套件](../audit/README.md) 中。

## 添加回归用例

- 在对应模块按可观察行为命名。同一行为的输入变体用 `pytest.mark.parametrize` 和可读的用例 ID。
- [conftest.py](conftest.py) 提供训练状态 `state`、数据目录 `dataset`、S3 服务 `s3_server` 和默认客户端 `storage`。多个客户端或不同配置用 `make_storage(**overrides)`，测试结束后自动关闭。
- [ckpt_helpers.py](ckpt_helpers.py) 提供 CPU 张量、分片输入和有超时的轮询。优先用临时文件或 [S3 服务](s3_stub.py) 注入故障。必须控制进程内时序或模拟依赖缺失时，用函数级 `monkeypatch` 并验证故障确实触发。

## 上游用例

| 来源及许可 | 本地适配 |
| --- | --- |
| [PyTorch DCP v2.6.0 · test_planner.py](https://github.com/pytorch/pytorch/blob/v2.6.0/test/distributed/checkpoint/test_planner.py) · [许可](licenses/pytorch.txt) | [test_load_plan.py](planning/test_load_plan.py) 的 `test_dcp_*` 覆盖 `test_load_with_resharding`、`test_load_with_world_size_diff_by_one` 和 `test_create_read_item_from_chunks`。将源片内元素偏移换算为文件字节偏移，并核对目标拷贝位置。按 `test_strict` 和 `test_load_different_sizes_throws` 补充混合键和形状冲突。用本地索引构造输入，无需安装 torch。 |
| [PyTorch DCP v2.6.0 · test_checkpoint.py](https://github.com/pytorch/pytorch/blob/v2.6.0/test/distributed/checkpoint/test_checkpoint.py) · [许可](licenses/pytorch.txt) | [test_save_gathered.py](planning/test_save_gathered.py) 与 [test_cluster_recovery.py](recovery/test_cluster_recovery.py) 的 `test_dcp_*` 覆盖 `TestDistributedFailure` 的 `test_save_error_handling` 和 `test_load_error_handling`：rank 0 规划失败、选版失败及非 rank 0 的 `run_id` 不一致或分片损坏须同步传播给所有 rank，不卡死 collective。 |
| [PyTorch DCP v2.6.0 · test_file_system_checkpoint.py](https://github.com/pytorch/pytorch/blob/v2.6.0/test/distributed/checkpoint/test_file_system_checkpoint.py) · [许可](licenses/pytorch.txt) | [test_plan_roundtrip.py](planning/test_plan_roundtrip.py) 的 `test_dcp_*` 覆盖 `test_load_rowwise_to_colwise` 与 `test_switch_between_sharded_tensor_to_tensor`（含均分与 `[8, 24]`、`[10, 22]` 非均分分片和整张量双向切换）。 |
| [Google Orbax v0.12.13 · checkpoint_manager_test.py](https://github.com/google/orbax/blob/v0.12.13/checkpoint/orbax/checkpoint/v0/checkpoint_manager_test.py) · [许可](licenses/orbax.txt) | [test_save_async_faults.py](async_save/test_save_async_faults.py) 的 `test_orbax_*` 覆盖 `test_no_overwrite_existing`、`test_save_same_step` 与 `test_save_gcs_with_unfinalized_checkpoints`：验证同步与新建 `AsyncSaver` 重复保存已提交 step 时拒绝覆盖、保留原版本且重启不误删，以及未提交残目录被恢复忽略并可正常提交。 |
| [Google CRC32C 1.1.2 · ExtendTest](https://github.com/google/crc32c/blob/1.1.2/src/crc32c_extend_unittests.h) · [许可](licenses/google-crc32c.txt) | [test_checksum.py](io/test_checksum.py) 对默认实现和强制 Python 回退运行 `StandardResults`、`BufferSlicing` 和 `LargeBufferSlicing`。48 字节向量枚举全部 1,176 组切点，2,048 字节向量抽查对齐边界及其相邻位置。 |
