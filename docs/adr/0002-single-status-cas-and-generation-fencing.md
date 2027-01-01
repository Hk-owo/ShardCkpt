# ADR-0002：远端控制面收拢为单点 `step_N/STATUS` CAS 并强制条件写探针

- **状态**：Accepted
- **日期**：2026-11-18
- **关联文档**：[`docs/design/generation-and-fence.md`](../design/generation-and-fence.md)
- **关联代码**：`commit/generation.py`、`storage/object.py`、`storage/upload.py`

## 背景（Context）

对象存储上如果直接按 `step_N/rank_r/...` 覆盖写入，重试或并发写者会导致两类致命正确性漏洞：

1. **跨代混血版本**：尝试 A 传了 rank 0 后崩溃，尝试 B 补齐 rank 1..3，合并后的 `.metadata` 覆盖校验与块 CRC 全部通过，恢复端却静默拿到不同时刻拼凑出来的损坏模型。
2. **跨 key 并发提交窗口**：第一版代际设计曾将写权指针（`step_N/GEN`）与总提交点（`step_N/COMMIT`）拆为两个对象。在旧代通过 `GEN` 检查与写出 `COMMIT` 之间，若新代抢走 `GEN` 但尚未提交，旧代仍有极窄并发窗口偷跑写出 `COMMIT`。
3. **S3 兼容端点静默忽略条件头**：部分老旧或误配的 S3 兼容存储会忽略 `If-None-Match` / `If-Match` 头并返回 `200 OK`，若静默降级会导致整个 fence 机制形同虚设。

## 决策（Decision）

1. **代际物理隔离**：每次保存尝试分配单调递增的代际前缀 `step_N/gen_<seq>-<writer>/`，不同尝试永不共享数据与索引 key，重试失败永不破坏已提交版本。
2. **控制面收拢为单对象 `step_N/STATUS`（v3）**：将写权 `active` 与已提交权威 `committed` 合并进唯一对象 `step_N/STATUS`，两者共享同一份 `ETag`：
   - 开代（`acquire`）通过 `If-None-Match: *` 或 `If-Match: <etag>` 推进 `active`，原样保留 `committed`。
   - 总提交（`finalize`）对同一 `ETag` 执行单次 `If-Match` CAS 写入 `committed`。一旦新代抢走写权，`ETag` 立即变化，旧代提交在服务端必然收到 `412 Precondition Failed`（`FencedError`），从数学上消除跨 key 并发窗口。
3. **三处 fence 检查点**：acquire（B）→ 每 rank 写 L2 前核验 `STATUS.active`（L2-pre）→ rank 0 单点 CAS 写 `STATUS.committed`（L3）。
4. **条件写硬前置与 4 步探针**：`S3Config.conditional_writes="require"` 为默认；首次写前在 `._ckpt_probe/<uuid>` 执行 4 步能力探针（首写、重复写拒、过期 ETag 冲突、正确 ETag 交换），任一步不符立即抛 `UnsupportedConditionalWrites` 拒绝写入；`conditional_writes="off"` 降级为严格只读端点。

## 备选方案（Alternatives Considered）

- **保留 `GEN` + `COMMIT` 双对象并用 `sealed` 中间态缓解**：仍无法彻底消除 `list` 后到写 `COMMIT` 之间的跨 key 窗口，且状态转换更复杂。
- **引入外部分布式锁（etcd / ZooKeeper / DynamoDB）**：引入额外高可用运维组件，违背 ShardCkpt 无常驻外部协调服务的轻量目标。
- **条件写不可用时降级为无 CAS 单写者写入**：在故障重启、僵尸进程延迟重试时 fence 静默失效，会引入不可察觉的静默数据污染，风险远高于拒绝写入。

## 后果与权衡（Consequences）

### 正向收益
- 彻底消除跨代混血与跨 key 并发提交窗口，无需外部锁服务。
- 已提交版本在同 step 重试失败后字节完好无损。
- 端点能力不足在启动首次写入即显式暴露（fail-closed）。

### 代价与风险
- 要求对象存储服务端真正支持 `If-None-Match` / `If-Match`（AWS S3、MinIO、SeaweedFS 新版本均支持；不支持的端点仅可只读）。
- `STATUS` 是单 step 内的单点 CAS 对象，若被外部人为删除，该 step 立即不可恢复（GC 会降级保护最大序号代目录避免误删）。

### 缓解措施 / 验证方式
- `tests/io/test_conditional.py`（CAS 与 409 MPU 重开用例）与 `tests/commit/test_generation.py`（含 `list` 期间被抢代必然 412 回归测试）全量覆盖。
