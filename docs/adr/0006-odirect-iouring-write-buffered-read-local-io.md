# ADR-0006：本地 IO 顺序写 `O_DIRECT + io_uring`、随机读 buffered 并保留纯 Python 回退

- **状态**：Accepted
- **日期**：2026-11-11
- **关联文档**：[`docs/design/local-io-and-integrity.md`](../design/local-io-and-integrity.md)
- **关联代码**：`include/ckpt/io/uring.hpp`、`include/ckpt/storage/local_file.hpp`、`src/`、`bindings/python.cpp`、`storage/local.py`

## 背景（Context）

本地 NVMe 读写是大模型 checkpoint 吞吐的核心瓶颈，且读、写两种访问模式截然不同：

1. **写路径（大文件顺序写）**：每次保存写出数 GB 到数十 GB 数据；若走标准 buffered IO，会将大量一次性写入的冷数据灌满 OS page cache，挤占训练数据集预读缓存并引发内核脏页回写抖动。
2. **读路径（按分片批量随机读）**：恢复或 Resharding 时读取的张量分片与子区间在文件内常常非 4096 对齐，且热副本刚写完或被多步连续读取时受益于 page cache；强开 `O_DIRECT` 会放大每次随机读到块边界并失去缓存复用。
3. **跨环境可开发性与可测性**：不是所有开发者机器或轻量 CI 环境都安装了 `liburing-dev` / `pybind11`，不能因缺少原生扩展就阻断业务逻辑开发与单测运行。

## 决策（Decision）

1. **读写分离的默认策略**：
   - 大文件顺序写默认 `direct_io = true`（`O_DIRECT` + `io_uring` 攒批提交 + `fsync` + 原子 `rename` + 父目录 `fsync`），并在 C++ 层显式校验 **buffer 地址、偏移、长度** 三者均按 `alignment`（4096B）对齐，不满足直接返回 `kInvalidArgument`；不支持 `O_DIRECT` 的文件系统（如 `tmpfs`）自动探测退化为 buffered。
   - 随机批量读默认 `direct_io = false`（buffered + `io_uring` `ReadRanges` 批量提交），**短读一律报 `kIoError`，绝不静默截断**。
2. **零额外线程的单线程 `io_uring` 归属模型**：调用线程自行填充 SQE 与收割 CQE，避免 C++ 侧线程池和锁竞争；Python 绑定层记录创建线程 ID，跨线程调用立抛 `RuntimeError`，并在 IO 全程释放 GIL（`gil_scoped_release`）。
3. **无异常的 C++ `Status` 边界与零拷贝 Buffer 协议**：C++ 核心不抛异常，仅在 `pybind11` 绑定层统一翻译为项目 Python 异常；写路径零拷贝引用 Python buffer 并通过 `keepalive` 保护直至 `sync()` 完成。
4. **保留同构纯 Python 回退**：`LocalStorage(engine="auto")` 在未编译 `ckpt_native` 时自动回退到纯 Python（`write + fsync + os.replace + dir fsync` 与 `pread`），临时文件名与落盘字节与原生路径完全等价。

## 备选方案（Alternatives Considered）

- **读写统一开启 `O_DIRECT`**：随机读非对齐区间需要在用户态手动做块对齐与 bounce buffer 裁剪，增加复杂度且丧失本地热副本 page cache 命中收益。
- **在 C++ 层维护后台 IO 线程池（如 `pread`/`pwrite` 池）**：引入线程创建、任务队列锁与跨线程上下文切换；`io_uring` 单线程即可实现高并发队列深度（默认 `depth = 32`）。
- **强依赖原生扩展、不提供 Python 回退**：显著抬高本地开发、快速实验与非 Linux 环境单测门槛。

## 后果与权衡（Consequences）

### 正向收益
- 写路径绕过 page cache、不干扰训练数据预读；读路径保留热缓存与批量系统调用优势。
- 显式对齐守卫将隐蔽的内核 `EINVAL` 提前转化为可读的 `ValueError`。
- 纯 Python 回退保证了极佳的可移植性与测试便利性。

### 代价与风险
- 需要维护 native 与 Python 两套引擎的一致性测试；`ctest` 必须在支持 `O_DIRECT` 的真实文件系统（如 ext4/xfs）上指定 `TMPDIR` 跑，避免 `/tmp` 为 `tmpfs` 时掩盖对齐 Bug。

### 缓解措施 / 验证方式
- `tests/cpp/local_file_test.cpp`（CI 在 ext4 工作目录下运行）、`tests/io/test_native.py`、`tests/io/test_local_write.py`、`tests/io/test_local_read.py` 锁定两套引擎语义与字节等价。
