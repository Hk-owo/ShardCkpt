# ADR-0009：轮次隔离（`run_id`）与单轮次内 `step` 严格单调递增

- **状态**：Accepted
- **日期**：2026-12-10
- **关联文档**：[`docs/design/recovery-and-coordination.md`](../design/recovery-and-coordination.md)、[`docs/design/save-async.md`](../design/save-async.md)
- **关联代码**：`storage/base.py`、`storage/upload.py`、`commit/local.py`、`commit/coordinator.py`、`saver/client.py`、`commit/gc.py`

## 背景（Context）

大规模预训练经常出现两类时间线分叉场景：

1. **人工回滚重训（Branching）**：训练跑到 `step_1000` 发现 loss spike 或数据污染，运维决定从 `step_800` 回滚重新训练。如果新训练直接往同一个存储前缀写入 `step_810`，自动恢复扫描「最大已提交 step」时仍会错读旧分支的 `step_1000`，且 GC 的 `superseded` 判据会把新分支正在写的 `step_810` 当成过时残片误删。
2. **单轮次内同 step 重复提交与本地热副本错配**：如果同一轮次内允许对已经放行或已提交的 `step_N` 反复覆盖保存，本地目录（按 `step_N/` 单层存放，不建代际子目录）会覆盖旧数据，同时难以判断本地 `step_N/` 究竟对应远端 `STATUS.committed` 的哪一代际。

## 决策（Decision）

1. **引入轮次标识 `run_id` 与物理前缀隔离（R14）**：
   - 本地目录与远端对象存储前缀统一通过 `run_scope` / `local_run_root` 按 `<root>/<run_id>/step_N/...` 物理隔离（`run_id=None` 保持平铺兼容单轮次简单用法）。
   - 同一轮次崩溃重启复用同一 `run_id`；人工回滚重训时启用新 `run_id`，恢复源显式指向旧 `run_id` 的目标 `step`，后续保存全部写入新 `run_id`。
   - 自动恢复与 GC 均严格限定在当前 `run_id` 作用域内，绝不跨轮次读取或误删历史分支。
2. **同一 `run_id` 内 `step` 严格单调递增（C3 / Q2）**：
   - 只要门闸裁决放行 `step = N`，本轮水位线 `_max_step` 即推进至 `N`；即便第 `N` 步后续异步落盘或上传失败，也不允许回头重存 `<= N` 的 step（遇 `<=` 直接拒绝报错），直接保存后续步数。
   - 续训恢复成功后，同轮次将水位线对齐至 `recovered_step`；跨轮次回滚则新轮次水位线从头计数。
3. **本地 `GENERATION` 标记文件绑定热副本同一性（R6 / C2）**：
   - 本地版本目录维持 `step_N/` 扁平布局（R15 明确不做本地代际子目录隔离），通过额外写出 `step_N/GENERATION` 记录 `(step, generation, run_id)`。
   - 恢复时集群先锁定目标 `(run_id, step, generation)`，各 rank 纯本地比对 `GENERATION` 标记一致才允许直读本地热副本，否则立即判定过期走远端下载。

## 备选方案（Alternatives Considered）

- **回滚时硬删除目标前缀下所有 `step > rollback_step` 的版本**：一旦误操作不可逆丢失旧实验现场，且在回滚清理未完成前仍存在误读风险。
- **在本地磁盘同样引入 `step_N/<gen>/` 代际子目录（R15）**：单集群写者配合严格单调 `step` 与 `run_id` 隔离后，同一轮次不会覆盖重存同一 step；本地增加代际目录只会抬高本地路径与 GC 复杂度，没有额外收益。

## 后果与权衡（Consequences）

### 正向收益
- 彻底解决跨轮次回滚后的「最大 step 倒挂」与 GC 误删问题，同时完整保留历史分支供事后分析。
- 单轮内严格单调性让协调器、异步客户端与 GC 的推理前提变得极为简洁清晰。
- `GENERATION` 文件用极小成本彻底封堵了本地热副本与远端代际错配的隐患。

### 代价与风险
- 运维或训练脚本在进行人工回滚重训时必须显式切换新的 `run_id`（同轮自动崩溃重启则保持同一 `run_id`）。
- 历史轮次的数据不会被新轮次 GC 自动清理，需由外部生命周期策略按轮次维度归档或清理。

### 缓解措施 / 验证方式
- `tests/recovery/test_cluster_recovery.py`（R6/R14 跨轮次回滚自动恢复验证）、`tests/commit/test_coordinator.py`（C3 重复/逆序 step 拒绝）、`tests/async_save/test_communication.py`（`run_id` 隔离与 GC 不跨轮次误删）全量覆盖。
