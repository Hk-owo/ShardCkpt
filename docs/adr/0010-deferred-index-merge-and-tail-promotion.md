# ADR-0010：远端总提交不聚合索引，推迟至恢复端合并并支持重启尾巴提升

- **状态**：Accepted
- **日期**：2026-11-11（尾巴提升 R16b 补全于 2026-12）
- **关联文档**：[`docs/design/generation-and-fence.md`](../design/generation-and-fence.md)、[`docs/design/recovery-and-coordination.md`](../design/recovery-and-coordination.md)
- **关联代码**：`storage/upload.py`、`commit/coordinator.py`、`saver/worker.py`

## 背景（Context）

在多 rank 并行上传对象存储的场景下，最后一步需要确认全体 rank 均已落盘并宣布版本可见。传统做法要求 rank 0 在提交阶段从所有 rank 拉取（或下载）全部 `.metadata` 文件，合并为一份全局 `.metadata` 并执行覆盖校验后再写回对象存储。这种设计存在三处痛点：

1. **高频提交路径上的单点放大**：大模型万卡训练下合并索引可达数十 MB，每次提交都让 rank 0 读取、反序列化、验证并重写全部索引会显著拉长 L3 提交窗口，增加该窗口内崩溃的概率；
2. **rank 0 崩溃后的恢复盲区**：若全员 rank 都已成功写完数据、`.metadata` 与 L2 `rank_r/COMMIT`，唯独 rank 0 在落 L3 `STATUS.committed` 前崩溃，原本已经 100% 完整的最新 checkpoint 会白白浪费，白丢一个 checkpoint 间隔的训练进度；
3. **重跑幂等性**：若 `finalize_upload` 需要重做复杂索引合并，重跑成本高且容易引入中间状态。

## 决策（Decision）

1. **远端总提交（`finalize_upload`）极简化：只做 `list` + 单点 CAS**：
   - 各 rank 独立上传自己的数据文件、`.metadata` 与 L2 `rank_r/COMMIT`（带 `.metadata` 大小与 CRC-32C 及文件清单）。
   - rank 0 执行 `finalize_upload` 时**不下载也不解析各 rank 的 `.metadata`**，仅通过 `list(step_N/<gen>)` 确认每个期望 rank 的 `.metadata` 和 L2 齐备且无越界 stray rank，随即单点 CAS 更新 `step_N/STATUS.committed` 完成 L3 提交。
   - 跨 rank `.metadata` 读取、三坐标断言（`step` / `rank` / `generation`）、摘要校验、同名小状态冲突检查（R11）与全局 `CheckpointIndex.validate()` 统一推迟到低频的**恢复端（`open_object_version`）**执行。
   - 若用户希望在保存前即获得跨 rank 布局完整性保障，可显式开启 `planner="gathered"`（异步 M3 下走节点通信层 `PLAN_AUDIT` 树形逐层预去重审计）。
2. **重启尾巴提升（`promote_remote_tails` / R16b / C4）**：
   - 集群启动进入恢复前，rank 0 扫描远端当前轮次的最新在途代际：若发现其**所有期望 rank 的 L2 已齐备、唯独缺 L3 `STATUS.committed`**，直接幂等补写 L3 将该版本合法提升为可恢复版本；未凑齐 L2 的残缺代际一律不提升，交 GC 清理。

## 备选方案（Alternatives Considered）

- **提交期由 rank 0 下载全部 rank `.metadata` 合并写一份全局索引**：把几十 MB 的读-解析-校验-写开销放在高频保存关键路径上，增加 rank 0 内存压力与 L3 崩溃窗口。
- **不提供尾巴提升，缺 L3 一律丢弃**：会白白损失 rank 0 崩在最后一步的完整数据，而 L2 本身已经携带了全部可校验的提交证据，提升成本仅一次 `list` + 一次 CAS。

## 后果与权衡（Consequences）

### 正向收益
- `finalize_upload` 轻量、极快且天然幂等（已提交重跑 0 写入），显著压缩 L3 临界窗口。
- 重启时自动挽救「全员已传完、rank 0 崩在最后一步」的最新检查点，降低故障进度损失。
- 写路径与读路径职责清晰：写路径保原子与速度，读路径保全局自证与安全。

### 代价与风险
- 恢复端首次打开远端版本时需要读取各 rank 的 `.metadata` 与 L2 对象并在 rank 0 合并（在数百 rank 下耗时仍远小于权重下载，且同步/异步集群恢复下由 rank 0 统一探查后广播选版结果，避免 N 倍重复探查）。
- `planner="local"` 下若训练框架本身传错跨 rank 分片坐标，发现时机从提交期后移到恢复期（可通过开启 `planner="gathered"` 在写盘前前置拦截）。

### 缓解措施 / 验证方式
- `tests/commit/test_object_upload.py`、`tests/commit/test_generation.py`、`tests/recovery/test_download_integrity.py`（R11）、`tests/commit/test_coordinator.py`（C4/R16b 尾巴提升）与 `tests/async_save/test_communication.py` 验证完整闭环。
