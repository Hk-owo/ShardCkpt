# 对象存储端的代际（Generation）与 Fence 协议

> 一句话：**一次保存尝试 = 一代**。不同代落在不同 key 前缀下，每 step 唯一的共享状态对象 `step_N/STATUS` 只能通过 S3 条件写（`If-None-Match` / `If-Match`）修改，同时持有写权（`active`）与已提交权威（`committed`）。落后的写者写不了自己的分片提交点、提交不了新版本；已提交版本在重试失败后依旧可恢复，且**不存在跨 key 并发窗口**。

> 关联架构决策：
> - [ADR-0002：单点 `step_N/STATUS` CAS 代际隔离与条件写硬前置](../adr/0002-single-status-cas-and-generation-fencing.md)
> - [ADR-0010：远端总提交不聚合索引，恢复端延迟合并与尾巴提升](../adr/0010-deferred-index-merge-and-tail-promotion.md)

---

## 1. 为什么需要它

写入身份如果只有 `step`：`step_42/rank_3/{data,.metadata,COMMIT}`，三层提交点只解决了「齐不齐」，没解决「是不是同一次尝试」。

### 缺口 1：跨代混血版本（正确性 Bug）

```text
尝试 A（崩在第 2 个 rank）：step_42/rank_0/{...}, step_42/rank_1/COMMIT   ← 旧状态
尝试 B（补齐 rank 1-3）  ：step_42/rank_1..3/{...}                        ← 新状态
```

拼起来的 key 集合完全满足 `finalize_upload` 的检查；恢复端合并两份 `.metadata` 后 `index.validate()` 也会通过（分片区域按 rank 划分，跨尝试相同）。于是恢复端**静默拿到「rank 0 的旧状态 + rank 1..3 的新状态」**。块级 CRC 只证明「存的 = 当初写的」，抓不到这个问题。

`tests/commit/test_generation.py::test_retry_does_not_mix_generations` 是它的回归用例。

### 缺口 2：落后的写者与跨 key 窗口

- 任意进程都能覆盖共享提交对象；
- 重存同一 step 时就地覆盖已提交版本的 `rank_*/**` 对象，写到一半崩掉，那一版就从「可恢复」变成「不可恢复」；
- 如果把「写权（GEN）」与「提交点（L3 COMMIT）」拆成两个独立对象，新代抢走写权但还没提交前，已通过前段检查的旧代仍有极窄窗口偷跑写出 L3；把两者合进同一个 `step_N/STATUS` 对象后，抢代与提交共享同一份 `ETag`，新代一抢走写权旧代在服务端 `If-Match` 原子层必然 412 失败。

---

## 2. 术语与不变量

| 概念 | 定义 |
|---|---|
| **代（generation）** | 某个 step 的一次保存尝试：`gen_0007-1f3a9c2b` = 本 step 第 7 次尝试 + 写者 token。序号单调（`max(现有代目录, STATUS.seq) + 1`），不看时钟 |
| **fence token** | `(step, seq)`，字典序可比；`seq` 由 `STATUS` 的 CAS 成功顺序线性化 |
| **STATUS** | `step_N/STATUS`，本 step **唯一共享控制对象**，同时持有 `active`（写权）与 `committed`（已提交版本，未提交时为 `null`） |
| **L2** | 分片提交点 `step_N/<gen>/rank_r/COMMIT`（写一次即完成，带本 rank `.metadata` 的字节数与 CRC-32C） |

四条不变量：

1. **物理隔离**：不同代不共享任何数据/索引 key。重试永不改写已提交版本的对象。
2. **`STATUS.committed` 唯一权威**：恢复端只认 `step_N/STATUS` 里的 `committed` 字段及其声明的 generation；`committed == null` 时哪怕 `STATUS` 存在也不可恢复。重试新代时 `acquire` 只更新 `active`，原样保留 `committed`。
3. **fail-closed**：fence 检查「查不到 / 对不上 / 读失败」一律推定为落后，写者停止；恢复端或 GC 读不出来或遇到坏 JSON 直接报错/跳过，绝不猜。
4. **无租约**：没有心跳、TTL、mtime 阈值。`acquire` 只把 `active.seq` 往前推一格。

---

## 3. Key 布局

```text
[<run_id>/]step_42/
  gen_0007-1f3a9c2b/
    rank_0/
      __0_0.distcp
      .metadata
      COMMIT                  # L2：{format_version=2, step, rank, generation, seq, metadata, files}
                              #     metadata = {bytes, crc32c}
    rank_1/...
  gen_0006-9c4d0e11/          # 上一代：只可能是残片，归 GC
    ...
  STATUS                      # {format_version=3, step, active: {...}, committed: {...}|null}
```

- `STATUS` **不在代际前缀里**：它是本 step 唯一的可变 CAS 状态机（无中间 `sealed` 态，不保留远端 v1 无代际兼容）。

---

## 4. 协议

### 4.1 acquire（rank 0，每代一次）

```text
retry ≤ 4 次:
  r = GET step_N/STATUS
  404:   seq = next_seq(list(step_N), current=0)
         body = {active: {generation, seq, writer, ranks}, committed: null}
         put_if_absent(STATUS, body) == CREATED  ⇒ 我是第 1 代
                                     == EXISTS   ⇒ 重读（有人先到）
  200:   seq = next_seq(list(step_N), current=max(r.seq, r.committed.seq))
         body = {active: {generation, seq, writer, ranks}, committed: r.committed}
         put_if_match(STATUS, body, r.etag) == SWAPPED         ⇒ 我拿到这一代 ← CAS 线性化点
                                            == CONFLICT / GONE ⇒ 重读（被抢 / 被删）
超限 ⇒ FencedError("N 次 CAS 内没拿到写权")
```

`next_seq` 同时看 `STATUS` 与已有代目录：`STATUS` 被外部删掉时序号也不会回退。

### 4.2 upload（每 rank）

```text
verify_holder(generation)            # 读 STATUS 比对 active.generation；落后 ⇒ FencedError，不写 L2
每个数据对象: write_file(step_N/<gen>/rank_r/<file>, ..., if_none_match="*")
.metadata:   put_if_absent(...)
L2:          put_if_absent(...)      # 412 时 head 比对大小：幂等重跑 or 同代第二个写者
```

> **多 rank 必须先 `begin_upload()`**（或经由异步存储侧 `GEN_BROADCAST` 统一开代）：同步路径由 rank 0 分配代际并用一次 `all_reduce(MAX)` 广播（rank 0 提 `(seq, writer)`、其余提 0）。两个 rank 各自自动开代会落到不同的 `gen_*` 前缀下，那一版永远凑不齐。

### 4.3 finalize（rank 0）

```text
1. 读 STATUS（带 ETag）：
   - STATUS 不存在 ⇒ FencedError
   - committed.seq > mine ⇒ FencedError
   - committed.generation == mine ⇒ 直接返回（幂等，0 写入）
   - active.generation != mine ⇒ FencedError
2. list(step_N/<gen>)：每个期望 rank 的 .metadata + L2 都在；本代内不得有期望外 rank
3. 单点 CAS 提交：put_if_match(STATUS, active + committed=mine, status.etag)
   - 若期间有人抢走 STATUS，ETag 已变 ⇒ 412 CONFLICT ⇒ 重读确认非本人已提交 ⇒ FencedError
4. 同 step 旧代清理（reclaim_stale_generations）+ 有界保留（retain_remote_versions）
```

### 4.4 recover

```text
1. latest_remote_step（list step_N/STATUS 后从大到小 GET，跳过 committed == null，坏 JSON 默认报 FormatError）/ 指定 step
2. GET step_N/STATUS → committed（不存在或 committed == null ⇒ FormatError）
3. 只在 step_N/<committed.generation>/rank_r/ 下找索引与 L2
4. L2 声明的三坐标 (step, rank, generation) 必须与目标严格一致，否则 FormatError
5. 每个 rank 的 .metadata：比对 L2 的 bytes 与 crc32c，不符 ⇒ FormatError / ChecksumError
6. 合并索引（同名小状态冲突显式报错）→ validate()
```

### 4.5 三个检查点

| 点 | 谁 | 动作 | 落后时 |
|---|---|---|---|
| **B** acquire | rank 0 | CAS 推进 `STATUS.active` | `FencedError`，不写任何对象 |
| **L2-pre** | 每个 rank | `GET STATUS` 比对 `active.generation` | `FencedError`，不写 L2 ⇒ 这一代永远凑不齐 |
| **L3** | rank 0 | `If-Match` 单点 CAS 写入 `STATUS.committed` | `FencedError`，不提交版本 |

---

## 5. 失败模式矩阵

| 场景 | 服务端返回 | 动作 |
|---|---|---|
| 条件 PUT 时 key 已存在 | 412 | if-absent：`head` 比对大小 → 幂等成功 or `FormatError`（同代第二个写者） |
| CAS ETag 不匹配 | 412 | `acquire` 重读重试（有界）→ 超限 `FencedError`；`commit_status` 直接 `FencedError` |
| `If-Match` 但对象不存在 | 404 | `GONE`：`acquire` 退回 if-absent；`commit_status` 报 `FencedError` |
| 并发 delete 抢先 | 409 `ConditionalRequestConflict` | 普通 PUT 重试；**multipart 必须重新 `CreateMultipartUpload`**（`write_file` 内部重开一次） |
| in-flight MPU 被普通 PUT 抢先 | complete 412 | 正常路径：`head` 比对后 `EXISTS` |
| 端点忽略条件头 | 200 | 端点探针拦截，写入直接失败（见 §6） |
| `STATUS` 被外部删 | — | 降级为「目录里序号最大的那一代」受保护；无 `STATUS.committed` 时该 step 不可恢复 |
| `STATUS` 读不出来 / 坏 JSON | — | GC 记入 `unknown_versions` 一个代都不删；恢复端默认 fail-closed 抛错（R8 可选跳过） |
| 某 rank 的 `.metadata` 被改坏（长度不变） | — | L2 的 `crc32c` 比对失败 ⇒ `ChecksumError`，在合并索引之前 |

---

## 6. 端点能力探针

`S3Config.conditional_writes`：

| 值 | 语义 |
|---|---|
| `require`（默认） | 写路径必须 CAS；首次 `begin_upload` / `ensure_conditional_writes` 跑探针，不过即失败 |
| `off` | 端点降为**只读**：read / range / download / head / list 照常，所有写动作抛 `ConditionalWritesDisabled` |

探针（`S3Storage.probe_conditional_writes`）在一次性 key `._ckpt_probe/<uuid>` 上跑四步：

1. 首写 `If-None-Match: *` → `CREATED`
2. 重写同一 key → `EXISTS`，且读回内容没变
3. `If-Match` 用过期 ETag → `CONFLICT`
4. `If-Match` 用当前 ETag → `SWAPPED`，且内容确实换了

任何一步不符 ⇒ `UnsupportedConditionalWrites`，**不降级**：条件被静默忽略意味着 fence 失效，比保存失败危险得多。

---

## 7. 与 GC / 有界保留的关系

- **残片**：`plan()` 只删没有 `committed`、或被更新版本越过的前缀；`STALE_GENERATION`：同一 step 下**序号严格小于「最新一次尝试」**且不是 `committed` 的代整代删。
- **「最新一次尝试」看 `STATUS.active`，不看 `STATUS.committed`**：新代 `acquire` 后到提交成功前 `committed` 仍指旧代（或为 `null`），拿它当当前代会把在传的那一代删掉。判据取 `max(STATUS.active, 目录里序号最大的代)`；`STATUS` 读不出来则进入 `unknown_versions` 整 step 跳过，被删则降级为目录里序号最大的一代。
- **提交即清同 step 旧代**：`finalize_upload` 更新 `STATUS.committed` 后调 `reclaim_stale_generations()` 删掉序号更早的代（`reclaim_stale=False` 关掉）。
- **有界保留**：`retain_remote_versions` 读各 `step_N/STATUS` 过滤出 `committed != null` 的 step，只留最近 `keep` 代，按 step 整段删。
- **删除顺序**：整版 `STATUS → L2 → 数据`；单代 `L2 → 数据`。先删 `STATUS` 同时禁用恢复并 fence 残留写者，删到一半被打断也不会留下「看着完整」的前缀。详细 GC 规则见 [`gc-and-retention.md`](gc-and-retention.md)。

---

## 8. 已知边界

1. **不是分布式锁**：它保证「只有一个代能成为版本」且「旧代绝不会在并发窗口后偷跑提交」，不保证「同一时刻只有一个写者」。
2. **本地层不动**：`step_N/` 仍是单写者 + 原子 rename + `COMMIT`（L1），`STATUS` 是远端对象存储概念。`LocalStorage(conditional_writes=True)` 只给「把目录当远端」的仿真与 GC 测试用。
3. **跨轮次回滚隔离**：同轮次内由 `STATUS.seq` 线性化同 step 接管；跨轮次回滚分叉（如从 `step_1000` 退回 `step_900` 重训）通过 `run_id` 前缀隔离（见 [`recovery-and-coordination.md`](recovery-and-coordination.md) 与 [ADR-0009](../adr/0009-run-id-isolation-and-monotonic-steps.md)）。

---

## 9. 测试映射

| 性质 | 用例 |
|---|---|
| CAS 原语、条件只挂在 complete 上、409 重开 MPU | `tests/io/test_conditional.py` |
| acquire 的 CAS / 重试 / 超限 | `test_generation.py::test_acquire_*` |
| 落后写者写不了 L2 / 旧代提交不了 STATUS | `test_generation.py::test_stale_writer_*`、`test_finalize_with_stale_generation_is_rejected` |
| 单点 CAS 消除并发窗口（list 期间被抢代必然 412） | `test_generation.py::test_stale_generation_cannot_commit_after_new_generation_acquires_status` |
| 重试不混代（缺口 1 回归） | `test_generation.py::test_retry_does_not_mix_generations` |
| 已提交版本在重试失败后字节不变 | `test_generation.py::test_committed_version_survives_failed_retry` |
| 第二代接管 committed | `test_generation.py::test_second_generation_takes_over_the_commit` |
| 伪造混代 L2 / v1 格式被拒 | `test_generation.py::test_recovery_rejects_mismatched_*`、`test_rank_commit_rejects_legacy_v1_format` |
| 未提交 STATUS 被跳过、坏 STATUS fail-closed | `test_generation.py::test_latest_remote_step_skips_uncommitted_status_and_fails_on_corrupt_status` |
| 幂等重跑不产生写入 | `test_generation.py::test_finalize_is_idempotent_without_extra_writes` |
| 代际残片判据 / 删除顺序 / 只读端点 / 坏 STATUS | `tests/commit/test_gc.py` |
| 保留窗口整段删（含 STATUS 优先删） | `tests/commit/test_retention.py` |
