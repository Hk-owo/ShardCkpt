# 崩溃恢复补全与提交协调监控设计

> 本文档描述 ShardCkpt 崩溃恢复闭环（R1–R16b）与嵌入式提交协调监控层（C1–C4）的完整设计与契约。三阶段已全部落地并通过测试，并与 [`save-async.md`](save-async.md) 的异步三层架构无缝衔接。

> 关联架构决策：
> - [ADR-0001：无 `latest` 指针与三层递增提交点](../adr/0001-no-latest-pointer-and-three-tier-commits.md)
> - [ADR-0009：轮次隔离（`run_id`）与单轮 `step` 严格单调递增](../adr/0009-run-id-isolation-and-monotonic-steps.md)
> - [ADR-0010：远端总提交不聚合索引，恢复端延迟合并与尾巴提升](../adr/0010-deferred-index-merge-and-tail-promotion.md)

**状态：`✅ 已落地`（三阶段 R1–R16b / C1–C4 全部实现并通过测试）**

---

## 0. 总体架构与冻结前提

1. **单集群写者**：同一轮次下只有一个训练集群向目标存储前缀写入，不存在多集群并发抢写。
2. **嵌入式协调层（形态 A）**：不部署独立常驻协调服务；同步/嵌入式场景下每个 rank 挂一个轻量 `CommitCoordinator` 复用 `dist/` 集群通信抽象（单 rank 自动走 `SingleRankCollective`）；异步保存 M3 场景下上传协调与通信收口至 `saver/worker.py` 与 `saver/comm.py` 节点独立通信层（见 [`save-async.md`](save-async.md)）。
3. **数据面与控制面分工**：
   - **正常完成（远端见齐即提交）**：各 rank 后台上传完毕写各自的远端分片提交点（L2）；rank 0 后台见所有 rank 分片提交点齐备即直接写远端总提交点（L3），不等训练线程。
   - **异常与状态同步**：利用保存触发点全归约、启动/恢复入口与退出等待点同步控制面状态（开代、在途失败作废、重复提交拦截、目标版本锁定与加载复核）；异步 M3 进一步支持事件驱动 `INVALIDATE_EVENT` 实时广播止损。
4. **远端为唯一恢复权威**：开启远端存储时，恢复只认远端已总提交版本（`STATUS.committed`）；本地热副本仅用于加速读取同代际的远端已总提交版本，本地未传完的残余版本不用于恢复、交 GC 清理。
5. **不背历史无校验包袱**：不做旧版无 CRC 数据的兼容；R15 本地同 step 重存维持现状不做目录隔离。

---

## 1. 三阶段工作项总览

### 阶段一：零冲突恢复底座

| 编号 | 优先级 | 类别 | 工作项摘要 | 主要落点 | 状态 |
|---|---|---|---|---|---|
| R1 | P0 | 下载校验 | 汇总各 rank 分片提交点预期大小，下载后逐文件核对，临时本地 COMMIT 写入预期大小 | `storage/upload.py` | ✅ 已落地 |
| R10 | P0 | 校验盲区 | 小状态读取强制按块校验 CRC-32C（缺 CRC 直接报错） | `storage/recover.py`、`storage/upload.py`、`storage/local_load.py` | ✅ 已落地 |
| R11 | P0 | 校验盲区 | 补齐远端分片三坐标断言（`step` / `rank` / `generation`）；跨 rank 合并索引遇同名小状态显式报错 | `storage/upload.py` | ✅ 已落地 |
| R12 | P2 | 报错边界 | 直接加载缺 `COMMIT` 的 `step_N` 目录时明确报 `COMMIT missing` | `api.py` | ✅ 已落地 |
| R2 | P1 | 下载容错 | 单文件先写临时文件再原子替换；区分可重试/不可重试错误做单文件指数退避重试 | `storage/upload.py`、`storage/object.py`、`storage/base.py` | ✅ 已落地 |
| R3 | P1 | 下载容错 | 下载后本地按块校验失败时定向重下该文件 1 次；仍坏则定性远端损坏 | `storage/upload.py` | ✅ 已落地 |
| R4 | P1 | 现场清理 | 暂存目录内建锁文件并持 OS 排他文件锁；启动/GC 时非阻塞抢锁清理已死进程残留目录 | `storage/upload.py`、`commit/gc.py` | ✅ 已落地 |
| R8 | P1 | 版本选择 | 扫描远端 `STATUS` 默认严格模式；显式开容错且未指定 step 时告警跳过坏 `STATUS` | `storage/upload.py` | ✅ 已落地 |

### 阶段二：集群恢复闭环、热副本与轮次隔离

| 编号 | 优先级 | 类别 | 工作项摘要 | 主要落点 | 状态 |
|---|---|---|---|---|---|
| R5 | P0 | 热副本回退 | 本地热副本损坏/缺失默认告警、清理或隔离坏目录，并自动回退远端下载 | `storage/upload.py` | ✅ 已落地 |
| R6 | P0 | 热副本同一性 | 本地版本目录写入 `GENERATION` 代际标记文件；恢复时与集群锁定目标代际比对 | `storage/upload.py`、`commit/local.py` | ✅ 已落地 |
| R7 | P1 | 消除竞态 | 取消各 rank 各自探查远端；统一探查远端并由集群通信锁定目标 `(run_id, step, generation)` | `storage/upload.py`、`api.py` | ✅ 已落地 |
| R9 | P1 | 统一回退 | 仅版本自身损坏可触发回退；默认关闭，显式开启且未指定 step 时按候选列表全员统一回退 | `storage/recover.py`、`storage/upload.py` | ✅ 已落地 |
| R13 | P2 | 多 Rank 共识 | 串起「选版广播 → 本地比对/加载 → 加载后 `0/1/2` 全归约复核」闭环 | `dist/`、`saver/comm.py`、`api.py`、`storage/upload.py` | ✅ 已落地 |
| R14 | P2 | 轮次隔离 | 引入轮次标识 `run_id` 与前缀目录隔离（`<root>/<run_id>/step_N/...`），跨轮次回滚不删旧分支 | `commit/generation.py`、`storage/upload.py`、`api.py` | ✅ 已落地 |
| R16a | P2 | 远端清理 | 远端 GC 支持超时过期后自动列举并中止残留分片上传（MPU） | `storage/object.py`、`commit/gc.py` | ✅ 已落地 |

### 阶段三：提交协调监控闭环

| 编号 | 优先级 | 类别 | 工作项摘要 | 主要落点 | 状态 |
|---|---|---|---|---|---|
| C1 | P1 | 同步载体 | 扩宽保存触发点（快照门闸）全归约向量，搭便车携带各 rank 在途上传状态与异常 | `async_/machine.py`、`dist/`、`commit/coordinator.py` | ✅ 已落地 |
| C2 | P1 | 统一开代 | 触发点裁决允许开代后，由 rank 0 统一生成并下发 `(run_id, step, generation)`，本地落 `GENERATION` 标记 | `commit/coordinator.py`、`storage/upload.py`、`commit/local.py` | ✅ 已落地 |
| C3 | P1 | 重复/作废 | 同轮次内 `step` 严格递增（遇 `<=` 直接拒绝）；任一 rank 失败/超时则全员作废该代 | `commit/coordinator.py`、`async_/machine.py` | ✅ 已落地 |
| C4 | P1 | 启动/退出收敛 | 重启时仅提升「远端分片已齐、缺总提交点」的尾巴（R16b）；退出等待点做末代收敛 | `commit/coordinator.py`、`api.py`、`storage/upload.py` | ✅ 已落地 |

### 明确不做 / 维持现状

| 编号 | 结论 | 原因 |
|---|---|---|
| R15 | 🚫 维持现状 | 单集群写者下同 step 重存只发生在回滚重训，旧分支应切换 `run_id`；远端与前序版本已兜底，不做本地目录代际隔离 |

---

## 2. 阶段一详细设计：零冲突恢复底座

### R1：远端下载后的文件大小核对
1. 打开远端版本时汇总各 rank 分片提交点的 `rank_<r>/<file> → 预期大小`，核对合并索引引用的每个文件都在清单内，缺项报 `FormatError`。
2. 下载完成后逐文件比对 `实际大小 == 预期大小`，不符直接判截断/损坏（进入 R2/R3 容错或报错）。
3. 写临时本地 `COMMIT` 时使用分片提交点声明的预期大小，而非下载实测大小。

### R10：小状态读取强制分块 CRC 校验
1. 开启 CRC 校验时，要求小状态元数据必带完整 `crc_chunk_bytes` 与 `crc32c_chunks`（缺失或块数不匹配直接报 `FormatError`）。
2. 逐块计算并比对 CRC-32C，任一块不符抛 `ChecksumError`；关闭 CRC 校验时跳过比对。

### R11：远端分片三坐标一致性与同名小状态冲突
1. 每个 rank 的分片提交点与分片索引声明的 `step` 必须严格等于目标 `step`（与 `rank`、`generation` 组成三坐标完整门禁）。
2. 合并跨 rank 索引时，不同 rank 声明同名小状态直接显式报 `FormatError`，不再静默取最小 rank。

### R12：直接加载未提交的 `step_N` 目录
- 识别传入路径指向 `step_N` 且缺 `COMMIT` 时，明确报 `step_N: COMMIT missing`，不再误当父目录扫描。

### R2：单文件下载原子落盘与退避重试
1. 单文件统一先写临时文件，完成后原子替换为目标文件名；失败清理临时文件。
2. 区分错误类型：可重试错误（断流、超时、5xx、传输校验错）仅对单文件做有限次指数退避重试（默认 3 次），不连累其他并发文件；不可重试错误（对象不存在、鉴权失败）整批快速失败。

### R3：下载落盘后本地校验损坏的定向重下
1. 本地按块校验报损坏时定位出错文件，定向重下该文件 1 次再重试加载。
2. 重下 1 次仍失败则定性为远端该版本已损坏：精确指定 step 时直接报错；未指定 step 时交由 R9 统一回退；恢复报告记录重下与跳过信息。

### R4：`SIGKILL` / OOM 残留临时目录的安全清理
1. 创建临时目录时建立锁文件并持有 OS 级排他文件锁（进程强杀后由内核自动释放）。
2. 新恢复启动或本地 GC 时扫描历史临时目录，非阻塞抢锁——抢到说明原进程已死则安全删除，抢不到说明兄弟进程仍在使用则跳过。

### R8：坏 `STATUS` 跳过开关
- 默认保持严格模式（遇坏 `STATUS` 直接报 `FormatError`）；显式开启容错开关且未指定 `step` 时告警跳过无法解析的 `STATUS`，指定精确 `step` 绝不跳过。

---

## 3. 阶段二详细设计：集群恢复闭环、热副本与轮次隔离

### R5 + R6 + R7 + R9 + R13：统一集群恢复三步闭环

1. **选版对齐（R7 + R13）**：禁止各 rank 各自探查远端。由 rank 0 在当前 `run_id` 下统一探查远端（按需先执行 `promote_remote_tails`），生成候选 `(step, generation)` 倒序列表并广播全员。
2. **热副本核对与加载（R5 + R6）**：
   - 各 rank 拿当前锁定的 `(step, generation)` 与本地目录里的 `GENERATION` 标记文件做纯本地比对：一致则尝试读本地热副本，不一致走远端下载。
   - **R5 本地损坏回退（默认开启）**：本地热副本损坏或缺失时打告警日志、清理坏本地目录，自动改走远端下载该锁定代际，并在恢复报告记下回退原因。
3. **加载后全归约复核与统一回退（R9 + R13）**：
   - 全员将本轮加载结果编码为状态码：`0 = 成功`、`1 = 版本自身损坏可回退`（格式错/缺分片/截断/重下仍 CRC 失败）、`2 = 不可回退致命错误`（网络全断/鉴权失败/盘满/目标布局非法）。
   - 执行一次 `all_reduce(MAX)` 裁决：
     - `0` → 全员放行进入训练；
     - `2` → 全员一致报错退出；
     - `1` → 若允许自动回退（默认关闭，且精确指定 `step` 绝不回退），全员一致切到下一个候选 `(step, generation)` 重试；否则全员报错退出。

### R14：轮次隔离
- 同一轮训练及中途崩溃自动重启复用同一 `run_id`。
- 人工回滚到旧轮次某 `step` 重训时启用新 `run_id`，加载源显式指向旧 `run_id` 的该 `step`，后续保存全部落入新 `run_id` 前缀，历史轮次数据原样保留。

### R16a：远端残留 MPU 超时自动清理
- 远端 GC 列举当前前缀下超过 `mpu_timeout_seconds`（或所属代际已失效）的未合并分片上传并自动中止。

---

## 4. 阶段三详细设计：提交协调监控闭环

### C1：保存触发点搭便车全归约
- 扩宽快照门闸全归约整数向量，顺带携带各 rank 在途上传状态码（`InflightStatus`: `NONE / DONE / UPLOADING / FAILED`），一次通信同时得出「上一代是否作废/收敛」与「本步是否开新代」两个全局一致结论。

### C2：统一开代与本地代际标记
- 触发点裁决放行后由 rank 0 统一生成并下发 `(run_id, step, generation)`；各 rank 本地提交时同步落 `GENERATION` 标记文件；后台上传完毕各自写 L2，rank 0 后台见齐即写 L3。

### C3：防重复提交与在途失败全员作废
1. 同一 `run_id` 内新保存 `step` 必须严格大于已提交/在途最大 `step`，遇 `<=` 直接拒绝报错。
2. 任一 rank 上报某在途代上传失败或超时，全员统一宣告该代作废（停止上传、释放缓冲、不重跑旧 step，残片交由 GC 与 R16a 清理）。

### C4：启动尾巴提升（R16b）与收尾收敛
1. 重启恢复前，rank 0 执行 `promote_remote_tails`：若最新一代所有 rank 的 L2 已齐备、仅缺 L3，直接补写 `STATUS.committed` 合法提升；其余残片交 GC 清理。
2. 正常退出等待落盘时，等待最后一代远端总提交收敛或明确报错后再退出。

---

## 5. 测试映射

| 阶段 | 测试文件 |
|---|---|
| 阶段一（R1–R4, R8, R10–R12） | `tests/recovery/test_download_integrity.py` |
| 阶段二（R5–R7, R9, R13, R14, R16a） | `tests/recovery/test_cluster_recovery.py`、`tests/recovery/test_local_recovery.py` |
| 阶段三（C1–C4, R16b） | `tests/commit/test_coordinator.py` |
| 异步 M3 通信层收口与保护集联动 | `tests/async_save/test_communication.py` |
