# ADR-0003：基于单调性与 CAS 代际的无租约 GC、三类保护集与本地热副本窗口

- **状态**：Accepted
- **日期**：2026-11-16（M3 保护集扩展于 2026-12）
- **关联文档**：[`docs/design/gc-and-retention.md`](../design/gc-and-retention.md)
- **关联代码**：`commit/gc.py`、`saver/worker.py`

## 背景（Context）

分布式 checkpoint 若不及时回收，本地 NVMe 与远端对象存储都会在数小时内被写满；但错误的 GC 比不回收更危险——一旦误删正在写盘、正在上传或正在被恢复读取的版本，会直接破坏训练可靠性。传统方案往往依赖「心跳租约 + `LastModified` 时间阈值（TTL）」判断写者是否存活，但时钟偏移、网络抖动或大文件慢传都会导致租约误过期并引发灾难性误删。

## 决策（Decision）

1. **无租约、无 TTL 的纯函数残片判据（`commit/gc.py:plan`）**：
   - 仅依赖「`step` 单调推进」与「`STATUS` 代际号 CAS 单调递增」两条事实：
     - 本地冗余：远端最新尝试存在本 rank L2 且不在本地热副本窗口内（`uploaded`）；
     - 越过残片：存在 `M > N` 的远端已提交版本（`superseded`）；
     - 过期旧代：同 step 下非 `STATUS.committed` 且序号严格小于 `max(STATUS.active, 目录最大代)` 的前缀（`stale_generation`）。
   - 「最新且未完成」与「`STATUS` 损坏/远端不可达」一律保守跳过（fail-closed），宁晚收一代也不误删。
2. **残片回收与远端有界保留正交拆分**：
   - `plan()` 永不触碰已提交版本；
   - `plan_retention()` 仅裁剪已提交版本中超出最近 `keep` 代（默认 3）的旧版，挂在 rank 0 `finalize_upload` 落 L3 之后执行，裁剪失败不回滚提交。
3. **本地热副本窗口（`keep_local`，默认 1）**：
   - 保留最近 `keep_local` 个「远端已提交且本 rank 已上传」的本地副本，使最近一代回退零下载命中本地，同时远端 L3 仍兜底可靠性。
4. **异步模式下的三类动态保护集**：
   - 为 `collect()` / `GcWorker` 引入 `protected_steps` 动态回调，在当前 `run_id` 内保护「本地落盘中 / 等待或执行上传中 / 恢复读取中」三类步数，彻底杜绝后台定时 GC 抢跑误删。

## 备选方案（Alternatives Considered）

- **基于 `mtime` / TTL 租约判断过期**：时钟漂移、S3 限速或后台慢盘容易突破固定 TTL，导致活着的写者被当成死进程清理。
- **上传完成即删除全部本地副本（无热副本窗口）**：虽然节省本地空间，但软件故障快速重启时必须全量从远端 S3 重下，显著拉长 MTTR。

## 后果与权衡（Consequences）

### 正向收益
- 判据为纯函数，零外部时钟依赖、零心跳维护负担，极易通过单元测试穷举验证。
- 回收延迟上界恒定为一个 checkpoint 间隔，远端存储占用严格有界。
- 软件崩溃快速重启时优先命中本地热副本，避免重复拉取 S3。

### 代价与风险
- 要求每个 rank 使用独立的本地目录（不可多 rank 共享同一 `local_root`）。
- 若未切换 `run_id` 而手动回退 step 号，残片判据保守失效（不会误删，但旧残片需人工清理或待 step 追平后回收）。

### 缓解措施 / 验证方式
- `tests/commit/test_gc.py`、`tests/commit/test_retention.py`、`tests/recovery/test_local_recovery.py`、`tests/async_save/test_communication.py` 全面覆盖各类边界与竞态。
