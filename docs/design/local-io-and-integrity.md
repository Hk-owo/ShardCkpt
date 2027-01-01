# 本地 IO 内核、Python 绑定与双层数据完整性设计

本文档描述 ShardCkpt 的本地读写内核（C++20 `ckpt_core` + `pybind11` `ckpt_native`）、纯 Python 回退实现（`storage/local.py`）、本地恢复闭环（`storage/local_load.py`）以及客户端分块 CRC-32C 与对象存储服务端 CRC32 的双层完整性校验设计。

> 关联架构决策：
> - [ADR-0006：本地 IO 顺序写 `O_DIRECT + io_uring`、随机读 buffered 与纯 Python 回退](../adr/0006-odirect-iouring-write-buffered-read-local-io.md)
> - [ADR-0008：客户端分块 CRC-32C 与对象存储服务端 CRC32 双层校验](../adr/0008-layered-crc32c-and-s3-crc32-integrity.md)

---

## 1. C++ 本地 IO 内核（`include/ckpt/`、`src/`）

C++ 内核（静态库 `ckpt_core`）面向 Linux，目标是在**不额外创建后台线程**的前提下提供高吞吐、低抖动、零拷贝的本地文件读写原语。

### 1.1 错误模型（`include/ckpt/error.hpp`）

C++ 层全程不抛异常，所有可能失败的操作返回轻量值对象 `ckpt::Status`（`ErrorCode` + 错误消息），通过 `CKPT_RETURN_IF_ERROR` 显式传播，确保跨语言绑定边界清晰、无未捕获异常穿透。

### 1.2 `io_uring` RAII 封装（`include/ckpt/io/uring.hpp`、`src/io/uring.cpp`）

- `ckpt::io::Ring` 以 PIMPL 方式隐藏 `liburing.h` 头文件依赖，不污染公共头。
- 封装 `PrepRead` / `PrepWrite` / `PrepFsync` / `Submit` / `SubmitAndWait` / `PeekCompletion` / `PeekBatch`。
- **单线程归属模型**：`io_uring` SQ/CQ 本身非线程安全；由调用线程自己填 SQE、自己收割 CQE，避免线程间同步和额外线程池开销。

### 1.3 `LocalFile` 读写策略（`include/ckpt/storage/local_file.hpp`、`src/storage/local/local_file.cpp`）

| 路径 | 默认模式 | 关键行为与不变量 |
|---|---|---|
| **大文件顺序写**（`OpenWrite` / `WriteAt` / `Sync` / `WriteFile`） | `direct_io = true`（`O_DIRECT`） | 绕过 OS page cache，防止大体积 checkpoint 冲刷训练热数据页；按 `chunk_bytes`（默认 8 MiB）和 `depth`（默认 32）攒批提交 `io_uring` 写请求；`WriteFile` 走 `<final>.tmp.<pid>.<seq>` → `fsync` 数据 → `rename` → `fsync` 父目录的原子落盘协议 |
| **随机批量读**（`OpenRead` / `ReadRanges` / `ReadMany`） | `direct_io = false`（buffered） | 恢复期张量分片在文件内常非 4096 对齐，关闭 `O_DIRECT` 避免块边界放大读并复用热副本 page cache；一次批量提交全部区间并收割 CQE，**短读一律报 `kIoError`，绝不静默截断** |

#### `O_DIRECT` 显式对齐守卫与 `AlignedBuffer`

- 开启 `direct_io` 时，`LocalFile::WriteAt` 显式校验**内存地址、文件偏移、写入长度**三者均满足 `alignment`（默认 4096 字节），不满足时立即返回带清晰提示的 `kInvalidArgument`（不把难以排查的 `EINVAL` 留到内核返回）。
- 提供 `AlignedBuffer::Allocate(bytes, alignment)`（基于对齐分配器）供 C++ 与 Python 侧申请页对齐缓冲。
- 若目标文件系统不支持 `O_DIRECT`（如 `tmpfs`），内核探测后自动退化为 buffered IO，同时保证语义等价。

---

## 2. Python 绑定层（`bindings/python.cpp`、`native/__init__.py`）

`ckpt_native` 是 `ckpt_core` 的极薄 `pybind11` 包装，只负责四件事：

1. **异常映射**：将 `ckpt::Status` 映射为项目标准 Python 异常（`kNotFound` → `ObjectNotFoundError`，`kFormatError` → `FormatError`，`kInvalidArgument` → `ValueError`，其余 IO 错 → `StorageError`）。
2. **GIL 释放**：所有阻塞 IO 调用（`write_file`、`write_at`、`sync`、`read_ranges`、`read_file_ranges`）全程持有 `py::gil_scoped_release`，防止 IO 阻塞同进程其他 Python 线程。
3. **零拷贝 Buffer 协议与生命周期保护**：
   - `SimpleBuffer`（读入）/ `WritableBuffer`（写入）直接通过 `PyObject_GetBuffer` 取底层指针交给 C++，无中间 `bytes` 拷贝。
   - `LocalFile.write_at` 是零拷贝异步攒批，绑定层将传入的 Python buffer 对象保存在 `keepalive` 列表中直至 `sync()` 完成才释放，防止悬垂指针。
   - 导出 `AlignedView`（包装 `AlignedBuffer` 并实现 Python buffer 协议），供 `PinnedBufferPool` 与测试直接分配 4096 对齐内存。
4. **单线程归属检查**：`LocalFile` 记录创建时的 `std::thread::id`，跨线程调用立即抛 `RuntimeError`，杜绝 `io_uring` 并发踩内存。

### 自动探测与纯 Python 回退（`storage/local.py`）

- `native/__init__.py` 自动将 `build/python/` 加入搜索路径并提供 `native.available()`。
- `LocalStorage(..., engine="auto" | "native" | "python")`：
  - `engine="auto"` 在 `ckpt_native` 已编译时自动走 native，未编译时静默回退到纯 Python（`preadv` / `write + fsync + os.replace + dir fsync`）。
  - 两者使用同构临时文件名 `<final>.tmp.<pid>.<seq>`，写出的文件字节与原子提交语义完全等价。

---

## 3. 本地恢复读闭环（`storage/local_load.py`）

本地恢复与 `save_local` 严格镜像，数据流固定为：

```text
文件 ──(批量读)──> pinned staging buffer ──(逐块 CRC-32C 校验)──> 目标 host 数组 ──(H2D)──> Device Tensor
```

1. **提交点门禁**：`storage/recover.py` 扫描最大带 `COMMIT` 的 `step_N/`，校验 `.metadata` 文件大小与 `COMMIT.metadata.crc32c`，再反序列化并执行全局覆盖校验。
2. **规划与窗口化**：`targets_for_layout()` → `build_load_plan()` → 按 `budget_bytes` 逐窗口执行。
3. **CRC 切分与扩读合并**：调用 `storage/crc_io.py: crc_read_units()` 将逻辑 `ReadItem` 映射为可校验的实际 IO 单元 `ReadUnit`。
4. **按文件批量读**：`engine="native"` 通过 `LocalFile.read_ranges` 一次 `io_uring` 提交落入 staging buffer；`engine="python"` 通过 `os.pread` 等价读取。
5. **先校验后交付**：窗口内全部块通过 CRC-32C 后，按 `CopySpan` 拷入目标 numpy 数组；所有窗口结束后每个张量执行一次 `backend.copy_h2d` 搬入目标设备。
6. **小状态强校验（R10）**：读取 `.metadata` 中的 `bytes`（`blobs`）时，开启 `verify_crc=True` 强制要求携带完整 `crc_chunk_bytes` + `crc32c_chunks` 并逐块校验，缺 CRC 直接报 `FormatError`。

---

## 4. 双层互补数据完整性校验

### 4.1 职责边界：本地层 vs 对象存储层

| 维度 | 本地分片与元数据层（`storage/checksum.py`） | 对象存储传输/落盘层（`storage/object.py`） |
|---|---|---|
| **算法** | **CRC-32C**（Castagnoli，反射多项式 `0x82F63B78`） | **CRC32**（IEEE，`ChecksumAlgorithm="CRC32"`） |
| **计算方** | 客户端（首选 `google-crc32c` 走 SSE4.2 / ARMv8 硬件指令；缺依赖回退纯 Python 查表） | 对象存储服务端在 PUT / multipart 独立重算比对，GET 带 `ChecksumMode=ENABLED` 回验 |
| **覆盖范围** | 每个分片/小状态的分块数据 + `COMMIT` 中 `.metadata` 整文件摘要 | 单个 S3 对象的上传/存储/下载传输链路 |
| **证明的语义** | 端到端：**「现在读出来的 = 当初训练写出来的」** | 存储边界：**「发回来的 = 服务端收到的」** |

### 4.2 均匀切块与元素边界对齐（`storage/checksum.py`）

写路径调用 `crc_chunk_bytes(length, itemsize=..., max_bytes=1 MiB)`：
- 若分片总长 `length <= max_bytes`：整片作为 1 块。
- 若 `length > max_bytes`：先算块数 `blocks = ceil(length / max_bytes)`，再按元素数均匀切分 `elems_per_block = ceil(elements / blocks)`，最终块长 `elems_per_block * itemsize`。
- **优势**：消除末尾几 KB 的细碎尾块，同时保证块边界落在张量元素边界上，读侧按块切分不会劈开单个元素。

### 4.3 读侧扩读策略（`storage/crc_io.py`）

校验只能针对**完整 CRC 块**进行。当逻辑读块只覆盖某个 CRC 块的一部分（如 Resharding 跨步读）时，提供三种 `crc_padding` 策略：

| 策略 | 行为 | 校验覆盖度 |
|---|---|---|
| `crc_padding="block"`（默认） | 将跨越头/尾的部分块扩读到完整 CRC 块边界，并合并落在同一块内的相邻消费项 | 100% 块均被校验，`unverified_bytes == 0` |
| `crc_padding="auto"` | 仅当 `实际使用字节 / 扩读后字节 >= crc_padding_ratio`（默认 `0.125`）时扩读；否则按原区间读取并如实计入 `LoadReport.unverified` / `unverified_bytes` | 在极端细碎读放大与完整性间权衡，**绝不假装校验过** |
| `crc_padding="none"` | 不扩读；仅完整覆盖的中间块参与校验，头尾部分块记入 `unverified` | 最小读放大，未校验字节显式可观测 |

---

## 5. 测试映射

| 覆盖内容 | 测试文件 |
|---|---|
| C++ `Ring`、`LocalFile`（`O_DIRECT`、短读、原子 rename、对齐校验） | `tests/cpp/local_file_test.cpp` |
| `ckpt_native` Python 绑定、GIL、零拷贝、跨线程拒绝 | `tests/io/test_native.py` |
| 本地写/读闭环、双引擎一致性、窗口化 staging | `tests/io/test_local_write.py`、`tests/io/test_local_read.py` |
| CRC-32C 算法、均匀切块、扩读合并、篡改拦截 | `tests/io/test_checksum.py`、`tests/io/test_crc_chunks.py`、`tests/io/test_crc_io.py` |
| 恢复门禁与小状态强制 CRC 校验 | `tests/recovery/test_download_integrity.py`、`tests/sim/test_fault.py` |
