# ADR-0008：双层互补数据校验——客户端分块 CRC-32C 与对象存储服务端 CRC32

- **状态**：Accepted
- **日期**：2026-11-12（元数据 CRC 进 COMMIT 于 2026-11-19，小状态强校验 R10 于 2026-12）
- **关联文档**：[`docs/design/local-io-and-integrity.md`](../design/local-io-and-integrity.md)
- **关联代码**：`storage/checksum.py`、`storage/crc_io.py`、`storage/local_load.py`、`storage/object.py`、`commit/local.py`

## 背景（Context）

大规模分布式训练中，静默位翻转（NVMe 坏块、内存 ECC 漏网、网络中间设备损坏）或索引被同长度篡改会导致恢复后模型权重静默损坏、训练 loss 发散却难以追溯。校验设计面临三个现实约束：

1. **粒度与读放大权衡**：如果只对整个数 GB 数据文件算一个全局校验和，Resharding 或按需读局部张量时必须读取整份文件才能校验，完全破坏局部读取意义；
2. **元数据防篡改**：原子 rename/PUT 只能防止半写，防不住「`.metadata` 长度不变但某个 `byte_offset` 被改坏」；
3. **S3 SDK 生态约束**：`botocore` 在未引入原生扩展 `awscrt` 时，内置支持的 `ChecksumAlgorithm` 包含 `CRC32` / `SHA1` / `SHA256` 但不含 `CRC32C`；而在客户端本地侧，`google-crc32c` 可直接调用 x86 SSE4.2 / ARMv8 硬件 `crc32c` 指令达到数十 GB/s 吞吐。

## 决策（Decision）

1. **双层职责分离、故意选用不同算法**：
   - **客户端分块层（CRC-32C / Castagnoli）**：写路径对每个张量分片与小状态按 `crc_chunk_max`（默认 1 MiB）做元素边界对齐的均匀切块，由客户端计算 CRC-32C 写入 `.metadata`；同时将 `.metadata` 原字节的长度与 CRC-32C 写入 L1 `COMMIT` 与 L2 `rank_r/COMMIT`。它端到端证明**「现在读出来的 = 当初训练写出来的」**。
   - **对象存储边界层（S3 服务端 `CRC32` / IEEE）**：`S3Storage` 在 PUT / multipart 上传时声明 `ChecksumAlgorithm="CRC32"`，在 GET / 下载时声明 `ChecksumMode="ENABLED"`，由服务端与 SDK 校验传输与落盘。它证明**「发回来的 = 服务端收到的」**，零额外 `awscrt` 依赖。
2. **读侧默认整块扩读校验，不静默假装校验过**：
   - `load_local` 默认 `verify_crc=True`、`crc_padding="block"`：跨越 CRC 块边界的部分读默认扩读至完整块并合并同块消费项，100% 块通过校验才交付数据。
   - 当用户显式选用 `crc_padding="auto"` 或 `"none"` 跳过部分块扩读时，未校验区间必须如实记录到 `LoadReport.unverified` 与 `LoadReport.unverified_bytes`，绝不静默伪造校验通过。
3. **小状态强校验与无旧格式兼容（R10）**：开启 `verify_crc=True` 时，小状态（`blobs`）同样强制具备完整分块 CRC-32C，缺失即报 `FormatError`。
4. **本地与纯 Python 双实现**：首选 `google-crc32c`（`memoryview` 通过 `np.frombuffer` 零拷贝视图喂入 C 扩展），缺依赖时回退纯 Python Castagnoli 查表实现。

## 备选方案（Alternatives Considered）

- **全链路统一强行用 `CRC32C`**：在 S3 侧要么强引入重量级 `awscrt` 依赖，要么在客户端手工逐片计算并拼装 `x-amz-checksum-crc32c` multipart 复合头，收益为零（同为 32 位检错能力）却显著增加依赖与复杂度。
- **全文件单一校验和**：无法在不整读文件的前提下验证局部 Resharding 读取的数据块。
- **使用密码学哈希（SHA-256 / BLAKE2b）校验 GB 级权重**：单核吞吐比硬件 CRC-32C 低一个数量级；Checkpoint 防护目标是硬件/传输静默损坏而非恶意对抗攻击，CRC-32C 已是存储工业界标准选择。

## 后果与权衡（Consequences）

### 正向收益
- 本地落盘、索引文件、小状态与对象存储传输形成无盲区的端到端完整性闭环。
- 硬件加速 CRC-32C 开销极低，且在异步模式下完全卸载到纯 CPU 存储子进程。
- 不引入 `awscrt` 等重型跨平台二进制依赖。

### 代价与风险
- `.metadata` 体积随分片总字节数线性增加（每 1 MiB 增加约 10 字节十六进制串，70B 模型约 8–10 MB 级别），需控制单步序列化与广播成本（已通过 `plan_id` 缓存和恢复端延迟合并缓解）。
- 两种 CRC 多项式不同（Castagnoli vs IEEE），文档与代码中必须明确区分，严禁混用。

### 缓解措施 / 验证方式
- `tests/io/test_checksum.py`、`tests/io/test_crc_chunks.py`、`tests/io/test_crc_io.py`、`tests/recovery/test_download_integrity.py`、`tests/sim/test_fault.py` 验证单字节篡改拦截、扩读合并与 `unverified_bytes` 统计准确性。
