# 分片垃圾回收（GC）与有界版本保留设计

> 一句话：依托「**step 单调推进** + **单点 `STATUS` 代际 CAS 推进**」两条不变量，ShardCkpt 实现**无租约、无 TTL、无心跳**的本地与远端残片回收、本地热副本窗口（`keep_local`）、远端有界保留（`keep`）、三类动态保护集以及残留临时目录与过期分片上传（MPU）清理。

> 关联架构决策：
> - [ADR-0001：无 `latest` 指针与三层递增提交点](../adr/0001-no-latest-pointer-and-three-tier-commits.md)
> - [ADR-0003：基于单调性与 CAS 代际的无租约 GC 与本地热副本窗口](../adr/0003-lease-free-gc-and-hot-local-recovery-window.md)

---

## 1. 三层提交点与回收分工

同一份数据在生命周期上有三个语义严格递增的提交点，每层只放开一个动作：

| 层 | 位置 | 证明什么 | 写者 | 放开什么 |
|---|---|---|---|---|
| **L1 本地** | `<rank_root>/[<run_id>/]step_N/COMMIT` | 本 rank 数据与索引已原子落盘 | 每个 rank | 允许上传到远端 |
| **L2 分片** | `<prefix>/[<run_id>/]step_N/<gen>/rank_<r>/COMMIT` | 本 rank 当前代分片已到远端 | 每个 rank | **本 rank 可回收本地 `step_N/`**（超出热副本窗口且不在保护集时） |
| **L3 版本** | `<prefix>/[<run_id>/]step_N/STATUS.committed` | 全员分片齐备，版本全局可恢复 | rank 0 | 恢复端可读；GC 可判定「训练已越过 N」（`superseded`）；可进入本地热副本窗口与远端保留窗口 |

L2 是解耦关键：它让本地磁盘回收不再等待「最慢的那个 rank」完成 L3 提交。

三类互不重叠的清理机制：

| 机制 | 触发点 | 清理对象 |
|---|---|---|
| **残片回收（`plan()` / `collect()` / `GcWorker`）** | 启动时、后台周期线程、运维 CLI | 本地已上传冗余副本、本地/远端被越过残片、同 step 被取代旧代、残留恢复暂存目录（R4）、远端过期 MPU（R16a） |
| **提交即清同 step 旧代（`reclaim_stale_generations`）** | `finalize_upload` 写入 L3 后 | 同一 step 下序号严格早于当前已提交代的 `gen_*` 前缀 |
| **远端有界保留（`plan_retention()` / `retain_remote_versions`）** | `finalize_upload` 写入 L3 后（默认 `keep=3`） | 远端已完整提交、但超出最近 `keep` 代窗口的最旧版本 |

---

## 2. 残片回收判据（纯函数 `commit/gc.py:plan`）

判据是纯函数，不碰 IO，输入为当前 `run_id` 作用域下的远端对象清单 + 各 step `STATUS` 解析结果 + 本地目录列表 + 动态受保护步数集合：

```text
versions   = { N | step_N/STATUS.committed != null }
current    = { N -> STATUS.committed.generation }
pointer    = { N -> STATUS.active.generation }
latest[N]  = max(pointer[N], 目录中序号最大的 gen)              # 最新一次尝试
rank_done  = { (N, r) | step_N/<latest[N]>/rank_r/COMMIT 存在 } # L2 只认最新一次尝试
gens       = { N -> {gen} | 远端存在 step_N/<gen>/ 前缀 }
prefixes   = { N | 远端存在 step_N/ 前缀 }
locals     = { N | <rank_root>/[<run_id>/]step_N/ 存在 }
protected  = 落盘中 ∪ 上传中 ∪ 恢复读取中 的 step 集合
superseded(N) ⇔ ∃M ∈ versions, M > N
```

### 2.1 删除与保留规则

| 位置 | 候选 | 删除条件 | 理由标签 |
|---|---|---|---|
| 本地 / 远端 | 任意 `N ∈ protected` | **永不删除**（优先于所有删除判据） | `protected` |
| 本地 | `step_N/` | `(N, 本rank) ∈ rank_done` 且 `N` 不在本地热副本窗口内 | `uploaded` |
| 本地 | `step_N/` | `superseded(N)` | `superseded` |
| 远端 | `step_N/`（整段前缀） | `N ∉ versions` 且 `superseded(N)` | `superseded` |
| 远端 | `step_N/<gen>/`（单代） | `gen ≠ current[N]` 且 `gen` 序号严格小于 `latest[N]` | `stale_generation` |

### 2.2 关键安全不变量

1. **「最新一次尝试」看 `STATUS.active`，不看 `STATUS.committed`**：新代 `acquire` 后到提交成功前，`committed` 仍指向旧代（或为 `null`）。判据取 `max(STATUS.active, 目录最大代序号)`，保证正在传输的新代与旧已提交代同时受保护。
2. **Fail-Closed 跳过未知版本**：若某 `step_N/STATUS` 损坏（坏 JSON / 不可读），将其记入 `unknown_versions`，该 step 下**一个代都不删**，也不进入本地热副本窗口。若 `STATUS` 被外部删除，降级为保护目录里序号最大的那一代。
3. **三类动态保护集（M3）**：在异步保存与启动恢复场景下，`collect()` 与 `GcWorker` 通过静态集合或动态回调 `get_protected_steps` 持续保护三类步数，且作用域严格绑定当前 `run_id`，绝不跨轮次误删：
   - 正在本地落盘的步数（`persisting`）；
   - 已落盘但正在等待或执行远端上传的步数（`uploading`）；
   - 正在被恢复读取的步数（`recovering`）。
4. **本地热副本层（`recovery_copy`）**：
   ```text
   reusable = sorted(N | (N, 本rank) ∈ rank_done 且 N ∈ versions 且 STATUS 合法可读)
   recovery = reusable[-keep_local:]     # 默认 keep_local = 1；0 表示上传完即删
   ```
   窗口内版本留在本地供 `load_checkpoint()` 零下载快速回退；远端尚未提交的版本永不进入热副本窗口。

---

## 3. 远端有界保留（`plan_retention` / `retain_remote_versions`）

与残片回收完全正交：`plan()` 永不删 `N ∈ versions` 的已提交版本，`plan_retention()` 只裁剪 `N ∈ versions` 中超出窗口的旧版本：

```text
window   = sorted(versions)[-keep:]      # keep 默认 3，必须 >= 1
to_prune = sorted(versions) - window     # 最旧优先，整段删除
```

- 触发锚点：rank 0 在 `finalize_upload` 成功写入 `STATUS.committed` 之后自动执行（`keep=None` 可关闭）。
- **裁剪失败不回滚提交**：`STATUS.committed` 已经落盘，裁剪异常仅记录于 `RetentionReport.aborted`，下次提交继续收敛。

---

## 4. 安全删除顺序与降级策略

### 4.1 镜像删除顺序（防半删可见）

删除顺序严格与写入顺序镜像，确保任意时刻被打断都幂等可重跑、绝不留下「看起来完整」的半残版本：

- **本地目录**：先删 `COMMIT`（L1）→ 再删目录内其余文件（含 `.metadata`、`GENERATION`、数据文件）→ `rmdir`。
- **远端整版**：先删 `step_N/STATUS`（同时禁恢复并 fence 残留写者）→ 再删各 `rank_*/COMMIT`（L2）→ 再删其余对象 → 本地目录后端顺手 `rmdir` 空目录。
- **远端单代**：先删该代内各 `rank_*/COMMIT`（L2）→ 再删其余对象。

### 4.2 故障降级

| 异常状态 | GC 行为 |
|---|---|
| 远端不可达（`list()` 抛 `StorageError`） | **本地回收整体跳过**，记录 `GcReport.aborted`，绝不把「查不到」当「可删」 |
| 远端为只读端点（`conditional_writes="off"`） | 远端候选记 `skipped(..., "remote_read_only")` 一个不动；本地判据照常执行 |
| `STATUS` 损坏 / 不可解析 | 该 step 进 `unknown_versions`，远端不删代、本地不将其视作热副本 |

### 4.3 伴随清理（R4 与 R16a）

- **R4 残留临时恢复目录清理**：下载暂存目录内建 OS 排他锁文件（进程 `SIGKILL`/OOM 后内核自动释放）。启动恢复与 GC 执行时对历史临时目录做非阻塞抢锁——抢到说明原进程已死则安全删除，抢不到说明兄弟进程仍在用则跳过。
- **R16a 过期远端分片上传（MPU）中止**：开启 `abort_stale_mpu=True` 时，GC 列举当前 `run_id` 前缀下超过 `mpu_timeout_seconds`（默认 3600 秒）或归属失效代际的未合并 MPU 任务并调用 `abort_multipart_upload`，防止进程强杀留下长期计费的孤儿分片。

---

## 5. 核心接口与前置条件

- **硬前置条件**：本地 `local_root` 必须**按 rank 独立目录**存放（每个 rank 独占自己的 `step_N/` 目录），禁止多 rank 共享同一本地目录。
- **接口概览**：
  - `commit.gc.plan(...) -> GcPlan` / `plan_retention(...) -> tuple[int, ...]`（纯函数，无 IO）
  - `api.gc_local(local_root, remote, *, rank, run_id=None, keep_local=1, dry_run=True, protected_steps=(), staging_dir=None, abort_stale_mpu=False, ...)`（默认 `dry_run=True`）
  - `api.retain_remote_versions(remote, *, keep=3, run_id=None, dry_run=False) -> RetentionReport`
  - `commit.gc.GcWorker`：后台周期回收线程（`start` / `stop` / `run_once` / `reports` / `last_error`），并在异步模式下托管于 `saver/worker.py` 绑定动态三类保护集。

---

## 6. 已知限制与测试映射

- **已知限制**：
  1. 远端 `StorageBackend.list()` 不返回对象大小，`GcReport.reclaimed_bytes` 仅统计本地 `stat` 字节数，远端记 `0`。
  2. 跨轮次回滚必须切换 `run_id`；若在同一 `run_id` 下手动将 `step` 回退到更小值，GC 保守失效（不误删，残片延后清理）。
  3. 「每 M 步永久归档一份」尚未实现，列入 [`architecture/roadmap.md`](../architecture/roadmap.md)。
- **测试映射**：
  - `tests/commit/test_gc_plan.py`：纯函数判据、热副本窗口
  - `tests/commit/test_gc.py`：执行器、代际残片、只读端点、坏 `STATUS`、周期线程
  - `tests/commit/test_retention.py`：远端有界保留窗口、删除顺序、幂等与裁剪失败不回滚
  - `tests/recovery/test_local_recovery.py`：本地热副本命中与回退下载
  - `tests/recovery/test_download_integrity.py` / `tests/recovery/test_cluster_recovery.py`：R4 锁文件暂存清理与 R16a 过期 MPU 中止
  - `tests/async_save/test_communication.py`：异步三类动态保护集与跨 `run_id` 隔离
