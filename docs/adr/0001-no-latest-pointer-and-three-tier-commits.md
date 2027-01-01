# ADR-0001：取消 `latest` 指针并采用三层递增提交点（L1 / L2 / L3）

- **状态**：Accepted
- **日期**：2026-11-11
- **关联文档**：[`docs/design/gc-and-retention.md`](../design/gc-and-retention.md)、[`docs/design/recovery-and-coordination.md`](../design/recovery-and-coordination.md)
- **关联代码**：`commit/local.py`、`storage/upload.py`、`storage/recover.py`、`commit/gc.py`

## 背景（Context）

分布式 checkpoint 写路径跨越「本地落盘 → 单 rank 上传 → 全集群版本完整」三个阶段。早期设计包含一个可选的 `latest` 指针文件（或对象），但很快暴露出两类结构性问题：

1. **指针双写不一致**：`latest` 是一份独立于版本提交点的可变状态，会产生「指针失效导致无法恢复」「GC 删除旧版本需同步维护指针」「多写者竞争写指针」三类额外故障面，却几乎没有性能收益（查找最新已提交版本本身只需一次 `list`）。
2. **本地回收与最慢 rank 耦合**：早期远端每个 rank 上传结束只写极简的 `DONE` 标记，缺少可校验的文件清单与元数据摘要；同时若本地磁盘回收必须等待全局版本提交，单个慢 rank 会拖住全集群本地盘空间释放。

## 决策（Decision）

1. **彻底移除 `latest` 指针**：`step=None` 的语义在本地与远端统一定义为「扫描所有合法已提交版本中的最大 `step`」。
2. **建立三层语义严格递增的提交点**：
   - **L1（本地 `step_N/COMMIT`）**：包含 `step`、`.metadata` 字节数与 CRC-32C 及文件清单，原子 rename 写出，放开本 rank 上传。
   - **L2（远端 `step_N/<gen>/rank_r/COMMIT`）**：取代原 `DONE`，同样记录本 rank `.metadata` 摘要与文件清单，放开**本 rank 本地冗余回收**（超出热副本窗口时），使本地空间释放与兄弟 rank 解耦。
   - **L3（远端 `step_N/STATUS.committed`）**：由 rank 0 在核验全员 L2 齐备后单点原子写出，放开全局恢复与 `superseded` 判定。
3. **镜像删除顺序**：删除版本时必须先删提交点（L3 → L2 → 数据；本地 L1 → 数据），确保任意中途打断都不会暴露半残版本。

## 备选方案（Alternatives Considered）

- **保留 `latest` 指针并在恢复时校验回退**：仍需维护指针写入、删除更新与过期处理逻辑，增加了状态机复杂度却省不下任何关键路径开销。
- **仅保留 L1 + L3（去掉 L2）**：本地中转副本必须等到全体 rank 传完并落 L3 才能释放，一个掉队节点会造成全集群本地 NVMe 空间堆积，且无法支持启动时对「L2 齐、L3 缺」的尾部提升。

## 后果与权衡（Consequences）

### 正向收益
- 消除一类经典双写与悬挂指针故障，版本可见性只有唯一权威来源。
- 本地磁盘空间回收按 rank 解耦，支持独立上传进度。
- L2 携带每 rank 文件大小与 `.metadata` 摘要，为恢复端下载校验（R1/R11）和重启尾巴提升（R16b）提供完备证据。

### 代价与风险
- 查找最新版本需要列举前缀（`list`）；在当前有界保留（默认 `keep=3`）与 `run_id` 隔离下，前缀内 step 数量恒定在个位数，列举开销可忽略。

### 缓解措施 / 验证方式
- `tests/io/test_local_write.py`、`tests/commit/test_object_upload.py`、`tests/commit/test_gc.py`、`tests/commit/test_retention.py` 验证无 `latest` 扫描、L2 门禁与镜像删除顺序。
