# tests/sim — 模拟测试方案

没有 GPU、没有对象存储、没有多机的前提下，用**仿真环境**验证 checkpoint 系统的
生命周期行为。这里只模拟「训练世界」和「故障」，不模拟真实训练数值。

## 为什么需要这一层

现有 431 个用例大多是**单点**的：保存能写、索引能解析、planner 求交正确、S3 后端
语义对。它们各自的假设没人交叉验证过：

- 「保存时写的字节」和「恢复时读的字节」是不是同一份（版本隔离、换布局）
- 多 rank 各写一片之后，拼起来的索引是否真能恢复（rank 间写者分配）
- 写到一半崩溃时，恢复端会不会吐出半份数据（提交点语义）
- 一次训练要存几百次，pinned 池、fd、请求数会不会随步数增长（资源）

这些只有把组件拼成**生命周期**才暴露，而且要能在 CI 上跑几秒而不是几小时。

## 运行方式

```bash
.venv/bin/python -m pytest tests/sim -q              # 默认套件（25 个用例，约 2s）
.venv/bin/python -m pytest tests/sim -m workload -s  # 规模/性能仿真（另 2 个，约 1s）
.venv/bin/python -m pytest -q                        # 全仓（sim 已并入默认套件）
```

| marker | 含义 |
|---|---|
| `sim` | 仿真测试（伪训练 loop / 多 rank / 故障注入），默认就跑 |
| `workload` | 规模与性能仿真，默认排除（`pytest.ini` 的 `-m "not workload"`） |

`tests/sim/sim.py` 是仿真部件（伪训练状态、device 张量构造、rank0 汇总），
`tests/sim/conftest.py` 把本目录加进 `sys.path` 并提供默认 `state` 夹具。

## 已有基础（可以放心依赖）

| 能力 | 位置 | 仿真里怎么用 |
|---|---|---|
| `MockCudaBackend` | `async_/__init__.py` | 用 host 内存冒充显存，`stats` 可断言拷贝次数/字节 |
| `s3_stub` | `tests/s3_stub.py` | 进程内 S3，真算校验和、multipart、copy |
| 数据生成器 | `tests/fixtures/make_data.py` | `build_specs` + `make_tensor` 造确定性 state |
| `PinnedBufferPool` / `SnapshotManager` | `async_/` | 长跑复用同一个池，统计 `reuses` / `in_use_bytes` |
| `LoadReport` / `SaveReport` | `storage/local_load.py` / `api.py` | 成本口径：`requests` / `amplification` / `d2h_bytes` |

## 分层方案

### L0 契约与等价性 — ⏳ 待补全

防止 mock 与真实实现漂移，成本最低，但需要真实现才有意义。

- `DeviceBackend` 契约用例：同一组断言参数化跑 `CpuBackend` / `MockCudaBackend`，
  将来 `CudaBackend` 原样复用（`allocate` / `copy_h2d` / `copy_d2h` / 越界 / stats）
- 引擎差分：`save_local(engine="python")` 与 `"native"` 产出的数据文件字节、
  `.metadata` JSON 逐字节相同（native 未构建时自动 skip）
- S3 后端契约：`s3_stub` 与 docker MinIO 跑同一套用例，靠 `mark.s3_real` 分流
- 现状：`tests/test_local_read.py` 已有一条「python 引擎读出同样字节」，但**没有**
  写侧的引擎差分，也没有 backend 契约层

### L1 单进程训练 loop 仿真 — ✅ 已落地

`tests/sim/test_train_loop.py`，8 个用例：

| 用例 | 守的性质 |
|---|---|
| `test_periodic_saves_are_individually_recoverable` | 12 步跑完，3/6/9/12 各自可恢复、内容与当时快照逐字节一致 |
| `test_each_version_keeps_its_own_bytes` | 版本隔离：step 3 不被 6/9/12 覆盖 |
| `test_resume_from_checkpoint_continues_the_same_trajectory` | 从 step 6 恢复再跑 6 步 = 一口气跑 12 步（确定性，无容差） |
| `test_tp_change_after_save_rebuilds_the_global_state` | TP 1 存 → TP 4 读，各 rank 拼回全局；whole 策略有读放大 |
| `test_many_steps_reuse_one_pool_without_leaking` | 18 步共用一块池：`in_use_bytes=0`、`reuses>0`、池不涨、fd 不涨 |
| `test_training_loop_works_for_other_dtypes[f16/bf16]` | f16/bf16 走完整闭环 |

伪训练在 `sim.TrainingState`：`array * 0.999 + noise(step, fqn)`，对同一
`(seed, step, fqn)` 必然产出同一字节，所以「恢复后继续训练」可以逐字节比对。

### L2 多 rank 分片仿真 — ✅ 已落地（rank0 汇总走 test-only 旁路）

`tests/sim/test_multirank.py`，6 个用例。`spawn` 起 N 个进程，每个 rank 用
`save_local(sources=..., rank=i)` 写自己那份，rank0 汇总成可恢复版本：

| 用例 | 守的性质 |
|---|---|
| `test_merged_version_is_globally_consistent` | 合并索引 `validate()` 通过；分片张量 tp 份、Replicate 1 份 |
| `test_every_tp_rank_rebuilds_the_global_state` | TP=4 存，每个 tp_rank 拼回全局；`tp=1` 整读同一份数据 |
| `test_replicate_shards_have_exactly_one_writer` | Replicate 只由 `default_writer` 选中的 rank 落盘；D2H 总量 = 数据量（无整份复制） |
| `test_blobs_are_written_by_their_own_rank` | `rng/rank_i` 各 rank 各一份，读回不串 |
| `test_merge_rejects_incomplete_coverage` | 少一个 rank → 汇总直接 `PlanError`，不留半份索引 |
| `test_merge_is_byte_identical_across_runs` | 同样输入汇总两次，`.metadata` 逐字节相同 |

**汇总旁路**：`dist/` 的 gather 还没实现（`dist/__init__.py` 只有 docstring），所以
`sim.merge_rank_versions()` 用「读回各 rank 的 `.metadata` + 硬链接数据文件」代替
collective。真 gather 落地后把这个函数换成通信实现，**用例一条都不用改**。

### L3 故障注入 — ✅ 部分落地（崩溃 / 提交点 / 写失败）

`tests/sim/test_fault.py`，11 个用例：

| 用例 | 守的性质 |
|---|---|
| `test_crash_before_commit_leaves_version_invisible` | 子进程写完数据与 `.metadata`、在写 COMMIT 前被 `SIGKILL`：目录有残缺、无 COMMIT，没有更新的提交，旧版本仍完整可读 |
| `test_resaving_a_committed_step_crashes_fail_closed[2 种]` | **重存同一个 step** 崩在写 COMMIT 前 / 写 `.metadata` 前：本地层没有代际隔离，这一版报废（`COMMIT` 还在、`latest_step()` 仍指向它），但两道门分别报错 —— 索引 CRC-32C（元数据门）与块 CRC-32C（数据门），绝不返回半份数据 |
| `test_failed_resave_deletes_the_previously_committed_version` | 重存同一 step 在 `PERSISTING` 阶段失败：`ABORTED` 清理删的是**整个 `step_N/`**，上一份已提交版本一起消失；与 `DROPPED`（`SNAPSHOTTING` 阶段失败，什么都不清理）语义相反 |
| `test_commit_gate_rejects_damaged_version[5 种]` | COMMIT 缺失 / `.metadata` 截断 / 数据文件缺失 / 数据文件截断 / COMMIT 清单漏文件 —— 全部在读第一个张量前 `FormatError` |
| `test_write_failure_leaves_no_newer_commit` | 写失败 → 没有更新的已提交版本，`latest_step()` 仍指向上一个版本 |
| `test_local_corruption_detected_by_default` | 改一个字节：默认按块 CRC-32C 校验，在读数据前抛 `ChecksumError`；显式 `verify_crc=False` 时才放行 |

崩溃注入是**确定性**的：不按时间随机 kill，而是让某一步直接 `SIGKILL`
（`sim.save_rank_then_die(before="commit" | "metadata")`）。首次保存只会落在
「数据齐、提交点缺失」；重存同一个 step 时还能落在「数据已换、索引与提交点未换」那
一步 —— 那是本地层没有代际隔离才会出现的半成品。

### L4 规模与性能仿真 — ✅ 最小版本落地

`tests/sim/test_scale.py`，2 个用例（`mark.workload`）。64 MiB state（8 × 8 MiB）：

| 用例 | 断言（只 gate 定量不变量） |
|---|---|
| `test_workload_save_load_invariants` | `requests == 张量数`、`amplification == 1.0`、`read_bytes == copied_bytes == h2d_bytes == 数据量` |
| `test_workload_tp_change_amplifies_reads_exactly` | TP 1→8 时 `amplification == 8.0`（整读策略的精确放大），本 rank 拿到的列逐字节正确 |

墙钟与峰值 RSS 只 `print`（`-s` 可见），**不设阈值** —— CI 抖动会把时间断言变成
flaky。实测参考值（本机，64 MiB）：save 250–700 MiB/s（首次含分配开销）、
load ≈ 500 MiB/s、峰值 RSS ≈ 240 MiB。

## 上传链路（已落地，测试不在本目录）

`storage/upload.py` 的上传闭环按「每 rank 独立上传 + rank 0 只 `list` 检查」实现，
用例在 `tests/test_object_upload.py`（10 个，走进程内 `s3_stub`）。它和本目录的分工：

| | tests/sim/ | tests/test_object_upload.py |
|---|---|---|
| 对象 | 本地目录闭环（发现 `save_local` 单 rank 校验缺陷的地方） | S3 上传闭环（PUT / Range GET / list / 分片 COMMIT / 版本 COMMIT） |
| 多 rank | `sim.merge_rank_versions()` test-only 汇总旁路 | 每 rank 独立上传，**没有汇总**，rank 0 只 list |
| 全局覆盖校验 | 在 rank0 的旁路里做 | 在**恢复端**合并索引后做 |

上传侧已经落地：**代际隔离与 fence**（`step_N/<gen>/rank_r/`，`STATUS` 用 S3 条件写做
CAS，落后写者写不了 L2、旧代提交不了 L3 —— 规格见 `docs/design/generation-and-fence.md`）、
**大文件分块流式上传**（条件挂在 `CompleteMultipartUpload` 上）、**条件写原语与端点
能力探针**（`tests/test_conditional.py` / `tests/test_generation.py`）。**上传成功后
的本地清理**（最新 1 代留作热副本）与**对象存储侧的有界保留**见「回收链路」一节的
``commit/gc.py``（用例在 `tests/test_gc.py` / `tests/test_retention.py` /
`tests/test_local_recovery.py`）。

上传侧待补：失败重试与后台上传队列（`save_async`）、`dist/` 真 gather/broadcast
（现在代际广播借用 `all_reduce(MAX)`）。

## 回收链路（已落地，测试不在本目录）

`commit/gc.py` 有两条互不重叠的判据：

- **残片**：只依赖两条不变量（step 单调推进 + 代际只能靠 CAS 前进）—— 远端有本 rank
  **当前代**的分片提交点 ⇒ 本地这份是冗余；存在更新的版本提交点 ⇒ 这一代是残片；
  同一个 step 下不在当前代际的前缀 ⇒ 被取代的尝试，整代删。没有租约、时间阈值或
  心跳，所以本地回收与「最慢的 rank」「写入者是否还活着」都无关；
- **有界保留**：远端只留最近 `keep` 代（默认 3）已提交版本，由 **rank 0 在
  `finalize_upload` 写完版本 `COMMIT` 之后**执行，从最旧的一代开始删，先删版本
  `COMMIT` 再删分片提交点与数据。

**本地恢复层**是残片判据的一个例外：最新 `keep_local`（默认 1）个「远端已有版本
`COMMIT` + 本 rank 已上传」的本地版本留着当热副本，回退时
`api.load_checkpoint(local_root=...)` 直接读它（`source="local"`、零下载），不满足
条件（没留 / 缺文件 / 多 rank 单 root 覆盖不全 / 远端没 L3）就回落下载。

| | 谁测 |
|---|---|
| 残片判据纯函数（删谁 / 留谁 / 为什么） | `tests/test_gc.py::test_plan_*` 等 9 条 |
| 执行器（dry_run / 上传后回收 / 残片 / 幂等 / 远端不可达） | `tests/test_gc.py` 8 条 |
| 周期线程（启动即跑 / 远端挂了继续跑） | `tests/test_gc.py` 2 条 |
| 有界保留（窗口 / 删除顺序 / dry_run / 幂等 / 裁剪失败） | `tests/test_retention.py` 10 条 |
| 代际残片（判据 / 执行器 / 单代删除顺序 / 只读端点） | `tests/test_gc.py` 8 条 |
| 本地恢复层（窗口 / 不越权的保留 / `keep_local=0`） | `tests/test_gc.py` 6 条 |
| 本地优先恢复（热副本 / 回落 / 强制下载） | `tests/test_local_recovery.py` 7 条 |
| 代际与 fence（CAS acquire / 落后写者 / 混代拒绝 / 恢复） | `tests/test_generation.py` 22 条 |
| 长跑不泄漏（目录数、池、fd） | 本目录的 `test_many_steps_reuse_one_pool_without_leaking` 尚未接入 GC |

## 待补全清单

**已落地：门闸跨 rank 一致化（correctness 前置条件，先于下面所有功能补全）**

`SnapshotManager.trigger()` 的判据原本是纯本地的（本 rank 的在途代数 + 池空闲块，
`_skipped_streak` 也各算各的），于是同一个 step 上可以 rank 0 `SKIP`、rank 1 `START`：
版本残缺（`finalize_upload` 的 per-rank `COMMIT` 永远齐不了），且一旦保存路径接入
collective 就是死锁。现在改为**一次 `all-reduce(MAX)` 统一裁决** —— 本地原因只是输入，
任一 rank 报「开不了新一代」则全体一致地 `SKIP` / `FORCE_WAIT`。

- 规格与设计细节：`docs/design/snapshot-gate.md`；用例：`tests/test_gate.py`（15 条，同进程
  `dist.ThreadedCollective` 并发多 rank）。
- 已锁住：「rank 1 池满、rank 0 空闲」⇒ 全体 `SKIP` 且 rank 0 一个字节都不分配；
  裁决序列逐 step 相等；`MachineStats.skipped/forced` 各 rank 相等；
  `FORCE_WAIT` 后的每轮重试都重新归约；归约超时 ⇒ 全体放弃、不落地 `step_N/`。
- **本目录仍缺的一块**：这些用例跑在**同一进程的多线程**里（`ThreadedCollective`），
  仿真侧的多 rank 仍是各自 `multiprocessing` 进程、没有跨进程 collective，所以
  「真跨进程 / 跨机」这条还没覆盖 —— 与下面第 1 条一起做（同一个 `Collective` 协议，
  换后端即可）。

下面按优先级排列，都是「现在缺前置条件」而不是「没想清楚」：

1. **`dist/` 真 gather**：落地后把 `sim.merge_rank_versions()` 换成 collective，
   L2 用例不变；同时可以删掉 rank 目录硬链接这一步。门闸要的
   `all_reduce(MAX)` 已落地（同进程后端），换真后端时与 gather 共用同一套超时与错误出口。
2. **S3 故障注入**：`s3_stub` 加故障模式（500/503、连接重置、超时、限速、
   `store.objects` 改字节模拟静默损坏），断言 `upload_local` 的重试 / abort / 幂等；
   再配合 `storage/object.py` 的对象级校验和验证「静默损坏必须被发现」。
   现在已有：结构性故障（缺分片提交点 / 缺索引 / 缺数据对象）、条件写的 412 / 404 /
   409、以及「端点根本不执行条件头」（`ignore_conditional_headers`）。
3. **磁盘满**：小 tmpfs 或 quota 下保存，断言状态机走 `ABORTED`、没有更新的提交、
   旧版本可恢复。
4. **反压链路**：`s3_stub` 限速 + `PinnedBufferPool` 满 → 验证 `D2HStream` 与
   `SnapshotManager` 的 `SKIP → FORCE_WAIT` 门闸在训练侧真的生效。
5. **L0 契约层**：`DeviceBackend` 契约参数化 + 写侧 python/native 引擎差分。
6. **真机切换**：`CudaBackend` 骨架 + `mark.gpu`；docker MinIO（`mark.s3_real`）；
   两台机器上的跨机读取演练。
7. **后台保存（✅ 已落地）**：`tests/sim/test_async_train_loop.py`（`save_async` + `NodeComm` + `AsyncSaver` + S3 后台上传仿真；单元测试见 `tests/test_shm_probe.py`、`tests/test_save_async_local.py`、`tests/test_save_async_faults.py`、`tests/test_save_async_comm_m3.py`）。
8. **`tiers/`**：分层存储落地后，仿真「本地命中 / 远端回源 / 副本选版本」。
9. **规模外推表**：把 L4 的 64 MiB 实测按 `state_dict` 体量线性外推到 7B/70B，
   给出「一次检查点预计耗时/带宽」的换算表。
10. **每 M 步永久保留一份**：现在远端只有「最近 `keep` 代」这一个窗口，长跑的回滚
    距离就是一个窗口；钉选需要独立的清单或前缀，落地后再仿真「窗口外仍有可回滚点」。

## 写新仿真用例的约定

1. **确定性**：不按时间/随机数注入，固定 `seed` 与 `step`；失败要能一次复现。
2. **以字节为准**：断言「文件里的字节 / 读回的字节」，不信内存中间态。
3. **只 gate 定量不变量**：读放大、请求数、拷贝次数、覆盖完整性；墙钟只记录。
4. **每个用例结尾自检不漏**：池 `in_use_bytes == 0`、`manager.active == ()`、
   fd 数不涨。
5. **模拟要能整体替换**：任何「因为 X 还没实现所以先这样」的旁路（目前是
   `merge_rank_versions`）必须集中在一个函数里，并在 docstring 写清替换条件。

## 已知发现

`save_local` 原来在单 rank 上调用 `index.validate()`（全局覆盖校验），任何带分片的
保存（TP / ZeRO）都会 `PlanError: shards cover ...`，与 README「覆盖校验分两层」
的描述不符。已在 `api.py` 改为 `index.validate(complete=False)`（单 rank 自检），
由 L2 的 `test_merged_version_is_globally_consistent` 锁住「汇总后全局校验通过」。
