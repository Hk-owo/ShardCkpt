# 异步保存：训练进程 / 存储进程 / 节点通信层分离设计

> 关联架构决策：
> - [ADR-0005：异步保存采用三层分离架构与 `memfd` 零拷贝数据面](../adr/0005-three-tier-async-saver-and-memfd-dataplane.md)
> - [ADR-0009：轮次隔离（`run_id`）与单轮 `step` 严格单调递增](../adr/0009-run-id-isolation-and-monotonic-steps.md)

**状态：✅ M0–M3 与文档同步已实现（M4 为可选优化，见 [`architecture/roadmap.md`](../architecture/roadmap.md)）**。`api.save_async()` / `start_saver()` / `close_saver()` 与 `saver/` 三层解耦架构均已落地并通过测试。

> 一句话：`save_async` 按**生产者 / 消费者 / 信息枢纽**三层彻底解耦：
> 训练进程只管决策、搬运显存权重进共享锁页内存并立刻继续训练；
> 存储进程（纯 CPU）包办对齐清零、附加小数据、校验和、本地落盘、远端上传协调与垃圾回收；
> 节点级独立通信模块（纯 CPU）负责跨节点信息汇聚、审计与广播转发，不碰训练梯度通信。
> 数据面走 `memfd` + `SCM_RIGHTS`，权重字节全程不过 socket。

## 实现偏差

| 本文写的 | 实际实现 | 原因 |
|---|---|---|
| `_reconcile` 仅校验 `threading.current_thread() is owner_thread` | `_reconcile()` 仍仅由训练侧入口（`save_async` / `SaveHandle.wait` / `done`）调用，内部以 `_reconcile_lock` 串行化 | 支持测试中在主线程构造 `AsyncSaver`、再在 `ThreadPoolExecutor` 工作线程跑各 rank 训练循环，同时保证 `ckpt-io` 后台线程永不触碰 `SnapshotManager` |
| 控制面仅用 `AF_UNIX` 路径 | `NodeCommServer` 同时支持 `unix://` 与 `tcp://` 地址（`make_tree_configs` 在 `base_dir` 路径超过 95 字节时自动回落回环 TCP） | 规避 Linux `sun_path` 107 字节上限导致深层 `tmp_path` 测试路径无法 bind |
| `GcWorker` 默认直接构造并运行 | `saver/worker.py` 始终持有 `GcWorker` 管理三类保护集；仅当 `config.gc_interval` 非空且配置远端时启动后台定时线程 | 确保即使未开启定时 GC，`PROTECT` / `persisting` / `uploading` / `recovering` 语义也统一一致 |
| `persist_snapshot` 直接复用 `persist_host_buffer` | `persist_host_buffer` 额外保留 `write_metadata_fn` / `write_commit_fn` 钩子并由 `api.persist_snapshot` 透传 | 保持现有 `tests/sim/test_fault.py` 与 `examples/e2e_sim.py` 对 `ckpt.write_commit` / `ckpt.write_metadata` 的故障注入兼容 |

---

## 0. 与当前底座的对齐摘要 & 落地进度

本计划最初起草于单点 `STATUS`、GC 补丁、R1–R16b 恢复底座和 `CommitCoordinator`（C1–C4）落地之前。
经讨论修订后，明确区分「**底座已就绪**」「**已拍板核心决策**」「**待施工里程碑**」三部分。

### 0.1 已在现有底座落地（本文不再重复设计）

| 原计划条目 | 现况与代码落点 | 对本计划的影响 |
|---|---|---|
| 单点 `STATUS`（替代旧 `GEN` + `COMMIT`） | ✅ `commit/generation.py`（`STATUS_FORMAT_VERSION = 3`） | 协议中的 `generation` 与 fence 语义直接对齐 `StepStatus` / `Generation` |
| §8 `promote_orphans()` | ✅ `storage/upload.py: promote_remote_tails()`（C4/R16b），恢复侧通过 `load_checkpoint_version(promote_tails=...)` + `broadcast_object` 选版 | **整段移除原 `promote_orphans` 提案**；恢复端尾巴提升直接复用现成实现 |
| §8 GC `superseded` 补丁 | ✅ `commit/gc.py: plan()` 已在 `if gens:` 分支加入 `if superseded(step):` | **移除该补丁任务**；异步只补充三类保护集（落盘 / 上传 / 恢复）与 R16a 参数 |
| 提交协调语义（C1–C4） | ✅ `commit/coordinator.py: CommitCoordinator`（开代、step 单调校验、异常全员作废、末代收敛） | 保留其提交与作废语义，按 §1 Q1 决议将**上传协调职责迁至存储侧**并对接独立节点通信转发层 |
| `run_id` 轮次隔离与本地代际标记（R6/R14） | ✅ `local_run_root`、`run_scope`、`write_local_generation` 已接入 `api.persist_snapshot` 与热副本校验 | `save_async`、`SNAP` 载荷与 worker 落盘补齐 `run_id` 和 `GENERATION` 标记 |
| `planner="gathered"` 与 `prepare_save_plan` | ✅ `api.py: prepare_save_plan()`、`persist_snapshot()` 已拆出 | `save_async` 支持 `planner="local" \| "gathered"`；`persist_snapshot` 在 `d2h_done()` 处切出 host 落盘段供 worker 复用 |
| M4 索引 `indent=2` | ✅ `core/index.py: CheckpointIndex.dumps()` 已使用 `indent=2` | **移除 `indent=2` 任务**；若仍需减体积，M4 讨论紧凑化格式 |

### 0.2 里程碑与进度总览

符号：✅ 已就绪 / ⏳ 未开始 / 🚧 进行中 / ⚠️ 有偏差。

| 里程碑 | 状态 | 落点 | 说明 |
|---|---|---|---|
| 前置底座（STATUS v3 / C1–C4 / R1–R16b / `promote_remote_tails` / GC `superseded`） | ✅ | `commit/`、`storage/upload.py`、`api.py` | 已合入 `main`（`5716583`） |
| 方案对齐拍板（Q1–Q5 + 三层架构 + 通信分化 + 恢复保护） | ✅ | 本文 §1 | 已讨论冻结，进入施工准备 |
| M0：`memfd` / 跨进程可见 / `O_DIRECT` 探针 | ✅ | `tests/async_save/test_shm_probe.py` | 验证零拷贝写盘链路成立 |
| M1：最小跨进程（本地层，单/双缓冲，存储侧负责清零与 `blobs`） | ✅ | `saver/`（`shm` / `protocol` / `persist` / `worker` / `client`）、`api.py`、`tests/async_save/test_save_async_local.py` | 含增量化 `PLAN`、I6 逐字节一致、单/双缓冲、`run_id` |
| M2：可靠性（心跳 / 看门狗 / 重启 / 熔断 / 启动清理） | ✅ | `saver/client.py`、`saver/worker.py`、`tests/async_save/test_save_async_faults.py` | 含 `PR_SET_PDEATHSIG`、心跳、`SIGSTOP`、熔断与 `fallback_sync` |
| M3：节点独立通信转发层 + 存储侧上传协调迁移 + GC 三类保护集 | ✅ | `saver/comm.py`、`saver/worker.py`、`commit/gc.py`、`commit/coordinator.py`、`storage/upload.py`、`tests/async_save/test_communication.py` | 树形聚合/审计/广播 + 实时作废止损 + 落盘/上传/恢复保护 |
| M4：可选优化（drain / 状态字 / 限速 / 真机 pinned / 索引紧凑化 / `validate` O(n)） | ⏳ | — | 保留为可选后续优化（`cudaHostRegister` 钩子与 `drain_on_parent_death` 开关已预留） |
| 文档同步（`README.md`、`tests/sim/README.md`、`examples/e2e_sim.py`、`docs/README.md`） | ✅ | `README.md`、`tests/sim/README.md`、`examples/e2e_sim.py`、`tests/sim/test_async_train_loop.py` | 已同步实现状态并接入异步演示阶段 |

---

## 1. 已拍板的核心设计决策（Q1–Q5 决议与架构演进）

### Q1 决议（核心架构）：三层解耦——上传协调迁至存储侧，通信抽离为节点级独立转发层

原方案中 `CommitCoordinator` 寄居训练进程，本质是为了复（白）用（嫖）训练框架的跨卡通信组做搭便车，但导致**生产者（训练）与消费者（上传保存）职责混杂**，且远端开代的网络抖动可能反过来卡住训练主线程。

**拍板架构（节点视角三层分离）**：
1. **训练进程（纯生产者，每卡一个，持有 GPU）**：只负责计算、过门闸、把显存权重搬入共享锁页内存、维护本地快照状态机与内存归还。**不感知远端对象存储，不承担上传协调。**
2. **存储进程（纯消费者 + 上传协调，纯 CPU）**：承接落盘、远端开代、远端上传、全员作废与全局提交、以及垃圾回收。绝不碰 GPU。
3. **节点独立通信模块（信息转发枢纽，每节点一个，纯 CPU）**：对内同时连接本机的训练进程与存储进程，对外连接其他节点的通信模块；**不掺和训练计算与 I/O 落盘，纯粹负责跨节点信息的收发、聚合、审计与广播转发**。
   - **收益**：
     - 职责彻底解耦，消除两套上传状态机冲突；
     - 通信与训练 GPU 梯度通道物理隔离，互不阻塞；
     - 跨机扇出按物理机缩小一个量级（如 8 卡机对外仅 1 个节点通信端）；
     - 突发上传失败不再需要干等到下一次保存门闸“搭便车”，存储侧可直接经独立通信层**事件驱动即时广播作废、当场中止传输止损**。

#### 跨节点通信模式的差异化选型（优选树形与广播，而非环形）

不同信息在体积、频率、同步语义上差异巨大，按类别分化通信方式（检查点场景以**小消息低延迟**和**可并行分治压缩的汇聚**为主，天然是**树形**而非**环形**的主场；环仅在 GB 级全量流水线带宽场景占优）：

| 信息类型 | 特征 | 通信方式 |
|---|---|---|
| 1. 保存准入门闸信号 | 极小（数字节）、每步保存必走、强同步、延迟敏感 | 本机先合并为节点摘要 → **跨节点轻量树形强同步归约**，得出全局唯一裁决 |
| 2. 布局规划（`gathered`） | 较大、极低频（仅首次或拓扑变化）、强同步 | **树形逐层预去重与区间合并**完成全局覆盖审计 → 主节点**仅广播极小确认指纹**（各卡凭确定性规则直接用本地计划执行，消除单点全量分发带宽瓶颈；极少数动态改派才走**树形扇出分发**） |
| 3. 远端代际号 / 全局提交状态 | 极小（数十字节）、按开写/提交触发、异步 | 主节点**一对多异步单向广播** |
| 4. 突发异常 / 作废取消信号 | 极小（数十字节）、偶发、非同步点 | **事件驱动即时广播**（谁失败谁立刻上报并扇出全员，当场停传止损） |

*(启动恢复时的选版广播 / 全员加载确认，以及退出时的末代收敛，复用上述轻量同步与广播通道。)*

### Q2 决议：`step` 严格单调性与 `run_id` 轮次隔离

- 全面接入 `run_id: str | None = None` 轮次隔离；回滚重训必须启用新 `run_id`，与旧轮次目录物理隔开。
- 同一 `run_id` 内**强制 `step` 严格单调递增**（对齐 C3.1）：只要门闸裁决放行第 `N` 步，本轮水位线即推进至 `N`；即便第 `N` 步后续异步落盘或上传失败，也不允许回头覆盖同号 `step`，直接存后续步数。

### Q3 决议：启动期长期设定 vs 单次保存输入严格分家

- **启动期长期设定**（`SaverConfig` / `start_saver` 固定，整个训练会话不变）：本地根目录、纯静态远端连接配置、`run_id`、独立通信层接入配置、并发深度（`max_inflight`）、连续跳过上限（`force_after_skips`）、心跳与熔断策略、GC 保留策略与过期分片超时。
- **单次保存输入**（`save_async` 每次传入）：`tensors`、`step`、`blobs`、`layout`、`rank`、`sources`、`planner`（`"local" | "gathered"`）、`alignment`、`engine`、`direct_io`、`crc_chunk_max`、`upload`、`on_error`。

### Q4 决议：`blobs` 写入与对齐空隙清零（`_clear_padding`）全部下放至存储进程

- **结论**：训练进程绝不做对齐空隙清零与 `blobs` 内存填充，统一交由**存储进程**在「内存 → 磁盘」数据流中完成。
- **理由**：
  1. 对齐空隙总量虽仅几 MB～几十 MB，但被切分成数千乃至上万段零碎区间；在训练进程运行时内循环清零会争夺 CPU 与 GIL，引发多卡同步训练的木桶抖动；
  2. 后台写盘耗时与当前步 GPU 训练完全解耦，存储进程多花几毫秒对训练吞吐影响为零；
  3. `blobs` 体积小（几十 KB～几 MB）且排在数据文件最末尾，将其与空隙清零一并甩给存储进程后，**共享锁页内存池可 100% 留给显存权重搬运**，最大化昂贵锁页内存的收益。
- **落地形态**（M1 可二选一，均不污染训练进程）：
  - 方案 4a（最简，复用整段 `write_view`）：`blobs` 随 `SNAP` 传入，存储进程以可写权限映射 `memfd`（或仅可写映射尾部）在写盘前完成 `blobs` 填入与 `_clear_padding`；
  - 方案 4b（更强只读隔离）：共享内存严格只读（仅存权重），存储进程写盘流按权重段清零空隙、在私有对齐缓冲区拼好 `blobs` 追加写入文件尾部（要求底层写盘支持分段/按偏移写）。

### Q5 决议：跨 `spawn` 传纯配置重建远端连接 + GC 三类受保护步数

- `S3Storage` 含不可 pickle 的 `boto3` 客户端，跨 `spawn` 仅在 `SaverConfig` 中传可序列化的 **`S3Config`**，在存储子进程内重建连接（`tests/s3_stub.py` 为真实 HTTP 服务，子进程经 `endpoint_url` 直接互通）。
- 存储侧 `GcWorker` 补齐现行 R4 / R16a 参数（`run_id`、`staging_dir`、`abort_stale_mpu`、`mpu_timeout_seconds`）。
- **GC 受保护步数集合（新增恢复保护）**：垃圾回收器执行清理前，必须保护三类步数禁止删除，且**严格限定在当前 `run_id` 内清理、绝不跨轮次误删**：
  1. **本地落盘中**的步数；
  2. **等待上传 / 正在上传远端中**的步数（直至本卡 L2 提交完成或被宣告作废）；
  3. **正在恢复读取中**的步数（启动恢复期间延迟启动 GC 或将目标步数锁入保护集，恢复彻底完成后释放）。

---

## 2. 目标与边界

```text
训练进程 (每卡一个，持有 GPU)                    存储进程 (spawn，纯 CPU)
├─ 驱动 GPU / 提交 D2H 拷贝（唯一碰 GPU 的）    ├─ 读 memfd → 处理对齐空隙与 blobs → CRC-32C
├─ SnapshotManager 状态机 + 本地水位线校验      ├─ 写数据大文件 → fsync → .metadata → GENERATION → COMMIT
├─ ShmPinnedPool 所有权（100% 专注权重搬运）     ├─ 上传协调（开代 / 远端上传 / 全局提交 / 即时取消）
├─ 本地保存计划构造 + 同步快路径                 ├─ GcWorker（保护集：落盘 / 上传 / 恢复）
└─ ckpt-io 线程（收发 / 心跳 / 重启 / 熔断）     └─ 不碰 GPU、不碰训练状态机
        │     └─── memfd（零拷贝权重通道，SCM_RIGHTS）───┘     │
        └──────────┐                                ┌──────────┘
                   ▼                                ▼
         节点独立通信转发模块（每物理机一个，纯 CPU，不碰训练梯度通信）
         ├─ 门闸：本机归约 → 跨节点树形强同步归约
         ├─ 布局：树形逐层去重/合并审计 → 广播确认指纹
         ├─ 代际/提交：主节点异步单向广播
         └─ 异常作废：事件驱动即时广播止损
```

**同步段目标**：`_reconcile` → 步数单调校验 → `prepare_save_plan`（本地确定性构造，或经节点通信层做树形覆盖审计）→ `trigger`（经节点通信层树形聚合得出全集群一致裁决）→ 提交全部张量 `D2HStream.submit_copy` → 注册末项回调入队 `outbox` → 立即返回 `SaveHandle`。**同步段不做清零、不写 `blobs`、不做 CRC、不序列化 `.metadata`、不写盘、不碰远端网络。**

**非目标**：不改本地提交点格式与读路径；`save_local` 保持原样（同步路径继续用 `PinnedBufferPool`）。

---

## 3. 冻结的决策

| # | 决策 | 理由 |
|---|---|---|
| D1 | 三层分离：训练进程（GPU）/ 存储进程（CPU）/ 节点独立通信转发层（CPU） | 生产、消费、通信彻底解耦；远端抖动零影响训练；失败可实时广播止损 |
| D2 | 数据面 `memfd_create` + `mmap` + `SCM_RIGHTS` | 不受 `/dev/shm` 限额；权重字节零 socket 拷贝；worker 持有 fd ⇒ 父死页仍有效 |
| D3 | 快照状态机、pinned 池、门闸执行在训练进程；`_reconcile` 仅在训练主线程 | 跨进程不共享状态对象；`SnapshotManager` 与内存池全程无锁 |
| D4 | 单条 `ckpt-io` 线程：发送、接收、心跳、重启、熔断 | socket 单写者；看门狗与重启逻辑独立于训练调用频率 |
| D5 | 恢复端尾巴提升复用现有 `promote_remote_tails`（L1+L2 齐、L3 缺） | 已在 `storage/upload.py` 落地，不再重复造轮子 |
| D6 | 不重放：worker 死亡 / 卡死 ⇒ 在途本地落盘代作废，等下个 checkpoint | 重放需重新 D2H，权重已演进，作废并按清单清理最干净 |
| D7 | 索引不回传，以盘上 `.metadata` 为权威 | 避免训练进程每代反序列化数 MB 索引 |
| D8 | 控制面**增量**：plan 由 `plan_id` 引用，只在变更时下发 | 2 万参数模型布局 ~8 MiB，平时每代控制帧 < 1 KiB |
| D9 | `drain_on_parent_death` 默认关闭 | 避免额外目录占用锁协议，归入 M4 可选 |
| D10 | `blobs` 写入与对齐空隙清零全部下放至存储进程 | 避免训练进程循环清零上万零碎区间引发 CPU/GIL 抖动；锁页内存 100% 留给权重 |
| D11 | 跨节点通信按消息类型分化，优选树形归约/审计与广播 | 门闸/作废/代际均为小消息拼低延迟，布局审计天然并行分治压缩，规避单点分发带宽瓶颈 |
| D12 | GC 保护集覆盖「落盘中 + 上传中 + 恢复读取中」三类步数且不跨轮次 | 防止异步落盘、排队上传或启动恢复期间目录被提前回收 |

---

## 4. 数据面

```python
# saver/shm.py
class ShmSegment:
    fd: int          # os.memfd_create("ckpt-pinned", os.MFD_CLOEXEC)
    view: memoryview # mmap(fd, capacity)；ftruncate 扩容，只增不减
    def ensure(self, nbytes: int) -> None
    def reallocate(self, nbytes: int) -> None   # 仅 in_use == 0

class ShmPinnedPool(BufferPool):        # 协议不变：acquire / release / has_free
    """块 = 段内 [offset, offset+length)；release 只由训练线程 _reconcile 触发。"""
```

- **对齐**：`mmap` 基址页对齐 + 块 `offset` 按 `alignment`（4096）切 ⇒ `LocalStorage._is_aligned()` 通过，`native.write_file` 走 `O_DIRECT` 零拷贝写盘成立。
- **空间专注权重**：按 Q4 决议，共享锁页内存优先专注显存权重搬运；对齐空隙清零与尾部 `blobs` 由存储进程负责（M1 先用可写映射完成补齐与整段 `write_view`，后续可按需演进为纯只读共享内存 + 存储侧分段追加写流）。
- **真机 pinned**：分配后 `cudaHostRegister(ptr, size, cudaHostRegisterMapped)` 才算 pinned（当前无 GPU 环境 mock 下 `pinned=False`）。若真机设备注册失败则 `save_async` 报 `UnsupportedDeviceError`，**不静默降级**。
- **fd 传递**：`spawn` 启动时只传 `AF_UNIX` socket；worker 就绪后通过 `send_fds` 发送 memfd；`reallocate` 后再发新 fd，worker 切换 `mmap` 并关闭旧 fd（仅在途代为 0 时允许 `reallocate`）。
- **可见性**：训练侧所有张量的 `D2HStream.submit_copy` 完成回调触发后，`ckpt-io` 线程才发送 `SNAP`，socket 系统调用本身提供内存屏障。
- **扩容与不做 trim**：`in_use == 0` 且新量级跨越阈值（1.5×）时 `reallocate`；有在途代时按现有空闲区间分配或阻塞门闸。异步路径不调用 `pool.trim()`，避免在途代 ≥ 1 时反复重建整段共享内存。

---

## 5. 控制面与跨节点通信协议

### 5.1 本机控制面（训练进程 ↔ 存储进程）
`AF_UNIX SOCK_STREAM`，4 字节长度前缀 + UTF-8 JSON（可读、可日志、worker 后续可平滑替换 C++ 实现）。

| op | 方向 | 载荷 | 频率 / 语义 |
|---|---|---|---|
| `PLAN` | T→W | `plan_id` + `items[]` + `blobs_meta[]` + `layout` + `crc_chunk_max` + `alignment` | 仅首代或 `plan_id` 变更 |
| `SNAP` | T→W | `gen`（本地代号 / 状态机序号）、`step`、`run_id`、`plan_id`、`buffer{offset,length}`、`blobs`（轻量附加小数据，由 worker 负责落入尾部与清零空隙） | 每代 |
| `PROGRESS` | W→T | `gen` `written` `elapsed` | 每 1 s（兼作心跳） |
| `DONE` | W→T | `gen` `step` `size` `data_bytes` `engine` `commit{metadata_bytes,metadata_crc32c,files}` | 每代本地落盘 `COMMIT` 完成 |
| `FAIL` | W→T | `gen` `step` `kind` `message` `state` | 本地写盘失败时 |
| `STARTUP` | T→W | `cleanup: [(run_id, step)...]`、`protected_steps: [step...]`（含恢复期保护） | 每次启动 / 重启 |
| `PROTECT` | T→W | `add_steps` / `release_steps`（例如恢复读取开始/结束通知 GC 保护） | 恢复生命周期事件 |
| `NEED_PLAN` | W→T | `plan_id` | worker 收到未知 `plan_id` 时回退索取 |
| `READY` / `CLOSE` / `BYE` | 双向 | — | 生命周期握手与优雅退出 |

**`plan_id` 增量缓存**：`plan_id = blake2b(规范化 SavePlan + alignment + crc_chunk_max)`（兼容 `local` 与 `gathered`）。训练侧维护 `_plan_sent: set[str]`，worker 重启时清空；worker 收到未知 `plan_id` 回 `NEED_PLAN` 兜底。

### 5.2 节点独立通信转发层（部署拓扑、树形组网与跨节点信息流，M3 落地）

#### 部署形态与三条隔离流
- **多机集群**：每台物理机启动 1 个独立的纯 CPU **节点通信转发进程**，对外开放跨机控制端口，对内开放本机套接字（本机全部训练进程与存储进程连入，上报卡号与角色）。
- **单机 / 测试**：退化为单节点直通模式，跨机树为空，本机内完成归约与广播，上层协议保持一致。
- **三条线物理隔离**：
  1. **权重数据流**：显存 → 本机共享锁页内存 → 本机磁盘 → 远端对象存储（绝不进通信转发进程）；
  2. **检查点控制流**：本机训练/存储进程 ↔ 本机通信转发进程 ↔ 跨机静态多叉控制树；
  3. **训练梯度流**：训练框架自带的显卡高速互联，与检查点控制树完全物理隔离。

#### 静态多叉树组网与断连处理
- **静态树拓扑**：直接基于集群启动的节点清单（节点总数、本机节点编号、各节点地址）按数学规则确定平衡多叉树的父子关系，子节点主动连向父节点自动成树，不引入外部协调服务或复杂选主协议。
- **断连策略**：
  - 强同步操作（门闸、布局审计、恢复选版/复核）：任一子树超时或断连立即沿树返回失败，**全体一致放弃本次操作**，绝不降级成局部各自为政；
  - 异步广播（代际号、全局提交、作废取消）：短时抖动允许有限次自动重连与幂等重发；节点彻底失联时该步无法凑齐 L2，超时后自动作废。

#### 四类跨节点原语
1. **门闸聚合（`GATE_REDUCE`）**：本机各卡先汇总为节点状态，跨节点走树形 `all_reduce(MAX)`，返回全集群一致裁决；
2. **布局审计（`PLAN_AUDIT`）**：`gathered` 模式下，本机先剪枝去重、树形逐层合并分片区间并校验覆盖完整性，主节点仅广播极小确认指纹（动态改派时走树形扇出）；
3. **代际与提交广播（`GEN_BROADCAST` / `COMMIT_BROADCAST`）**：主节点存储侧开代或落 L3 后，单向异步广播给全集群存储进程；
4. **异常作废事件（`INVALIDATE_EVENT`）**：任意节点存储侧本地失败或远端上传失败/超时（以及训练侧看门狗发现 worker 死亡时的补偿广播），立刻经通信转发层广播给全集群存储进程，当场置位取消标记中止上传。

---

## 6. 训练进程侧

```text
save_async(...)
  1. _reconcile()                          # 训练主线程唯一入口：drain inbox → DONE 推进 commit_ok / FAIL 推进 fail（归还 buffer）
  2. 校验同 run_id 内 step 严格单调递增（step > _max_step）
  3. plan, aligned_size = prepare_save_plan(..., planner=planner, ...)
     （local 本地确定性计算；gathered 经节点通信层树形审计并确认指纹）
  4. trigger = manager.trigger(step, nbytes=aligned_size)   # 经节点通信层树形聚合，得出全集群一致裁决
  5. if trigger.decision is not TriggerDecision.START:
         return SaveHandle(skipped=True, ...)
  6. 推进本轮水位线 _max_step = step
  7. 为 plan.items 逐项调用 D2HStream.submit_copy(tensor, buf, offset=item.byte_offset)
     对最后一项（或流尾屏障任务）挂 add_done_callback(...)：
       - 释放对原始 tensors 的强引用
       - 入队 outbox → 唤醒 ckpt-io 线程发 PLAN（若变更）/ SNAP（含轻量 blobs）
  8. return SaveHandle(...)
```

`ckpt-io` 线程循环（`select(timeout=1.0)`）：
1. drain `outbox` → 发 `PLAN`（若需要）/ `SNAP` / `PROTECT`；
2. 收消息 → 落 `inbox` 队列并唤醒等待 `SaveHandle.wait()` 的调用方；
3. 每次超时做健康检查：`process.is_alive()`；心跳超时（最老在途代距今无 `PROGRESS` > `heartbeat_timeout`）；必要时 `SIGKILL` + 退避重启。

关键约束：
- `tensors` 由 `SaveHandle` 强引用至 **D2H 完成**后释放（写盘仅需共享 `buffer`）。
- 训练进程**不做** `_clear_padding`，也**不把** `blobs` 写入共享内存，彻底避免训练侧 CPU/GIL 抖动。
- `D2HStream(max_inflight=...)` 需至少容纳当前在途代的所有张量拷贝，不允许在 `max_inflight >= 2` 时因前一代在途而卡住训练主线程。
- `_reconcile` **只在训练线程**调用（`save_async` 入口 / `handle.wait()`），确保 `SnapshotManager` 无需加锁。
- worker 死亡 ⇒ 在途本地落盘代全部 `FAIL(kind="worker_died")`；作废的 `(run_id, step)` 记入 `_discarded`，重启时作为 `STARTUP.cleanup` 下发。
- 熔断：`restart_window` 内重启超过 `max_restarts` ⇒ `AsyncSaver.dead = True`，之后 `save_async` 抛 `SaverDeadError`（可选 `on_worker_dead="fallback_sync"` 退回 `save_local`）。

---

## 7. 存储进程侧与 `persist_snapshot` 拆分

### 7.1 `api.persist_snapshot` 的边界拆分
原 [`api.py`](../../api.py) 中的 `persist_snapshot()` 同时负责「D2H 拷贝」和「host 处理与落盘」，现已拆分为两段：

在 `saver/persist.py` 抽取纯 host 落盘函数 `persist_host_buffer(...)`（同步 `persist_snapshot` 在 D2H 完成后共用，从结构上保证 **I6 逐字节一致**）：
1. 写入 `blobs` 至尾部对齐偏移并执行 `_clear_padding`（或在分段写入流中直接补齐零页与尾部 `blobs`）；
2. `_build_index(plan, buffer=buffer_view, step=step, layout=layout, crc_chunk_max=crc_chunk_max)` + `index.validate(complete=False)`；
3. 若 `aligned_size > 0`：`storage.write_view(f"{key}/{plan.file}", buffer_view[:aligned_size])` + 大小断言；
4. `metadata = write_metadata(storage, step, index)`；
5. `write_local_generation(storage, step, gen_id, run_id=run_id)`（若异步开代滞后于本地落盘，在拿到远端代际号后补写本地代际标记；无远端配置时清理旧代际标记）；
6. `record = CommitRecord.of_metadata(step=step, metadata=metadata, files=files)` → `write_commit(storage, record)`。

### 7.2 存储子进程主循环
```text
worker_main(sock, config):
  prctl(PR_SET_PDEATHSIG, SIGTERM); if os.getppid() == 1: exit
  按 config.remote_config (如 S3Config) 重建远端存储连接（若配置）
  接入节点独立通信转发层（若启用多卡远端协调）
  启动 GcWorker（带 run_id / staging_dir / abort_stale_mpu / mpu_timeout_seconds 与动态 protected_steps）
  recv fd (memfd) → mmap → 发 READY
  处理 STARTUP.cleanup → 逐个 delete_local_version(local_run_root(root, run_id), step)
  循环：
    PLAN    → 缓存至 _plans[plan_id]
    PROTECT → 更新恢复读取中的受保护步数集合
    SNAP    → 将 step 加入保护集（落盘中）
              → 从 buffer_view[offset : offset + aligned_size] 调用 persist_host_buffer(...)
                 （写盘期间按 1 s 节流发 PROGRESS）
              → 成功：发 DONE（含 metadata_bytes / metadata_crc32c / files）
                 → 若启用远端：交由存储侧上传协调器异步开代/收代际广播 → 上传 L2 → 主卡落 L3
                   （上传完成或作废后再将该 step 移出保护集）
                 → 若仅本地：直接移出保护集
              → 失败：就地 delete_local_version 清理残目录，移出保护集，发 FAIL
                 （若启用远端多卡：经节点通信层广播 INVALIDATE_EVENT 通知同伴止损）
    INVALIDATE_EVENT（来自节点通信层）→ 置位对应 (step, generation) 的 cancel_event 立即中止上传并移出保护集
```

- 存储进程内**禁止**任何 CUDA 操作与训练梯度集合通信。
- 远端抖动、开代延迟或上传失败**完全隔离在存储进程内**，绝不反噬训练主线程。

### 7.3 存储侧异步开代、远端上传与四类并发竞态（M3 细化）

**正常时序（本地落盘绝不等远端）**：
1. 存储进程收到 `SNAP` 后立即将 `step` 纳入保护集，专注完成本地落盘（L1）并立即回报 `DONE` 释放共享内存；
2. 主卡存储进程异步向远端抢占本步远端代际号，成功后经节点通信层单向广播 `GEN_BROADCAST` 给全集群存储进程；
3. 各卡存储进程同时满足「本地 L1 已落盘 + 收到本步远端代际号」两个条件时，补写本地 `GENERATION` 标记，随后独立上传数据大文件、索引与远端分片提交标记（L2）；
4. 本卡写完 L2 后将该 `step` 移出本卡上传保护集并通知主卡；主卡收齐并核验全员 L2 后，原子写入远端全局提交状态（L3）并广播 `COMMIT_BROADCAST`。

**四类并发竞态规则**：
1. **作废先到、本地后落盘**：存储进程维护近期**作废记录表**，收到 `INVALIDATE_EVENT` 先登记；本地 L1 落盘完毕一查表已作废，直接跳过上传并移出保护集；
2. **某卡存储进程突然崩死、来不及发作废**：训练侧看门狗在判定 worker 死亡、将在途本地代判失败的同时，通过本机通信转发进程**补偿广播一条 `INVALIDATE_EVENT`**，避免同伴卡傻等到上传超时；
3. **主卡开代失败或超时（远端断网 / 被抢占）**：主卡超过开代超时后直接广播 `INVALIDATE_EVENT`，全集群放弃本步远端上传并解除保护（已落盘的本地目录完好保留）；
4. **更新步数已 L3 全局提交**：收到 `COMMIT_BROADCAST(step = M)` 时，仍在排队或传输中的旧步数（`step < M`）直接中止上传并移出保护集，不浪费带宽。

---

## 8. 崩溃语义与已落地底座的衔接

### 8.1 崩溃窗口矩阵（三层提交点不变）

| 崩溃点 | 已写出 | 保留 | 归宿 |
|---|---|---|---|
| D2H 未完成 / `SNAP` 未发 | 无 | — | 必废（CUDA context 消失） |
| worker 本地写了一半 | 无 `COMMIT` | — | `STARTUP.cleanup` / `GcWorker` 删残目录 |
| **本地 `COMMIT` 已写（L1）** | L1 + `.metadata`（+ `GENERATION`） | **保留** | 多卡下作为上传源；本地热副本需待远端代际匹配且 L3 生效后可用 |
| 上传中、`rank_i/COMMIT` 未写 | 部分对象 / MPU | — | `INVALIDATE_EVENT` 即时中止；残片由 `stale_generation`、R16a MPU 超时或 `superseded` 回收 |
| **`rank_i/COMMIT` 已写（L2）** | L1+L2 | **保留** | — |
| **全 rank L2 齐、L3 缺** | L1+L2 | **恢复端自动提升** | 见 §8.2（已由 `promote_remote_tails` 落地） |
| L3 已写（`STATUS.committed`） | 全部 | 可恢复 | — |

### 8.2 与现有远端恢复 / GC 的衔接
- **恢复流程向新通信层收敛（非反向兼容）**：不强迫节点独立通信转发层反向兼容旧的笨重全量对象集合通信接口；相反，在 M3 落地 `saver/comm.py` 后，现有远端恢复流程（选版广播、全员加载结果归约确认、以及恢复期 GC 保护联动）直接适配并收口到节点独立通信转发层，使保存与恢复共享唯一一套检查点通信层。
- **尾巴提升**：`storage/upload.py: promote_remote_tails()`（C4/R16b）已在 `load_checkpoint_version(promote_tails=True)` 与恢复流程中落地，继续复用。
- **远端 `superseded` 回收**：`commit/gc.py: plan()` 已包含未提交且存在更大已提交 step 的 `SUPERSEDED` 判据。
- **GC 保护改造（M3）**：
  - 为 `commit/gc.py: collect()` 与 `GcWorker` 增加 `protected_steps: Iterable[int] = ()`（或动态回调 `get_protected_steps`）；
  - 保护集统一覆盖**三类步数**：① 正在本地落盘的步数；② 已落盘但正在等待/执行远端上传的步数；③ **正在被恢复读取的步数**（恢复流程接入新通信层后，启动恢复天然声明保护该步数，恢复完成后解除）；
  - 严格按 `run_id` 隔离作用域，绝不跨轮次误删历史轮次被外部/回滚读取的版本。

### 8.3 启动恢复与优雅退出时序（M3 细化）

**启动恢复时序（杜绝后台 GC 抢跑误删）**：
1. 各物理机先拉起节点通信转发进程，连成静态多叉控制树；
2. 主节点扫描远端（自动执行 `promote_remote_tails` 提升尾部齐全版本），选定目标 `step`、`source_run_id` 与远端代际号，经节点通信层单向广播给全集群；
3. 恢复期间后台定时 GC **默认保持暂停**（若存储进程已提前启动，则同步将目标 `step` 锁入 `protected_steps` 的恢复读取保护名单）；
4. 各卡按优先级加载数据（本机热副本 `run_id` 与 `GENERATION` 均匹配则直读本地，否则自动降级从远端下载），随后全集群经节点通信层做一次**树形聚合复核**，任一卡失败则全体一致报错中止；
5. 全员加载确认后：同轮次续训同步水位线 `_max_step = recovered_step`，跨轮次回滚则新轮次水位线从头计且 GC 严格绑定新 `run_id`；随后解除恢复保护并放行后台定时 GC。*(集群外部独立只读消费者不在本控制树内，由跨轮次隔离与远端保留窗口兜底。)*

**对称优雅退出时序**：
1. 训练进程等待最后一代显存拷贝与本地落盘（L1）完成；
2. 经节点通信层汇总全集群存储进程的远端上传进度，在退出超时窗口内等待末代远端提交收敛；
3. 依次优雅关闭存储进程、释放共享内存句柄，最后关闭节点通信转发进程。

---

## 9. 接口草案（对齐 Q3 决议）

```python
@dataclass(frozen=True)
class SaverConfig:
    local_root: str | Path
    remote_config: S3Config | None = None   # 可跨 spawn 序列化的纯静态远端配置（Q5）
    run_id: str | None = None               # 轮次隔离（R14 / Q2）
    ranks: tuple[int, ...] | None = None
    max_inflight: int = 1
    force_after_skips: int = 3
    max_restarts: int = 3
    restart_window: float = 60.0
    heartbeat_interval: float = 1.0
    heartbeat_timeout: float = 5.0
    on_worker_dead: str = "raise"           # "raise" | "fallback_sync"
    keep_versions: int | None = DEFAULT_KEEP_VERSIONS
    keep_local: int = DEFAULT_KEEP_LOCAL_VERSIONS
    gc_interval: float | None = None
    staging_dir: str | Path | None = None
    abort_stale_mpu: bool = True
    mpu_timeout_seconds: float = 3600.0
    faults: SaverFaults | None = None       # 测试注入用

def start_saver(
    config: SaverConfig,
    *,
    comm: NodeComm | None = None,           # 节点级独立通信转发层（唯一检查点通信抽象）
    world_size: int | None = None,
) -> AsyncSaver: ...

def close_saver(timeout: float = 30.0) -> None: ...

def save_async(
    tensors: Mapping[str, Tensor],
    *,
    step: int,
    blobs: Mapping[str, bytes] | None = None,
    layout: Mapping[str, int] | None = None,
    rank: int = 0,
    sources: list[ShardSource] | None = None,
    planner: str = "local",
    alignment: int = DEFAULT_ALIGNMENT,
    engine: str = "auto",
    direct_io: bool = True,
    crc_chunk_max: int = CRC_CHUNK_MAX,
    saver: AsyncSaver | None = None,
    upload: bool = True,
    on_error: str = "raise_next",
) -> SaveHandle: ...
```

```python
class SaveHandle:
    step: int
    decision: TriggerDecision
    reason: str
    snapshot: Snapshot | None
    @property
    def skipped(self) -> bool: ...
    @property
    def done(self) -> bool: ...
    @property
    def error(self) -> BaseException | None: ...
    @property
    def state(self) -> SnapshotState | None: ...
    def wait_d2h(self, timeout: float | None = None) -> None: ...
    def wait(self, timeout: float | None = None) -> SaveResult | None: ...
    def result(self) -> SaveResult | None: ...

@dataclass(frozen=True)
class SaveResult:                           # 不含 index，以盘上 .metadata 为权威
    step: int
    file: str
    size: int
    data_bytes: int
    d2h_bytes: int
    engine: str
    state: SnapshotState
    commit: CommitRecord
    generation: str | None = None
```

---

## 10. 文件清单

| 文件 | 变更内容 |
|---|---|
| `saver/config.py`（新） | `SaverConfig`、`SaverFaults`（含纯静态 `S3Config` 与 GC 参数） |
| `saver/shm.py`（新） | `ShmSegment`（`memfd_create` / `mmap` / `ftruncate` / `cudaHostRegister` 钩子）、`ShmPinnedPool` |
| `saver/protocol.py`（新） | 长度前缀 JSON 帧、`PLAN` / `SNAP` / `PROGRESS` / `DONE` / `FAIL` / `STARTUP` / `PROTECT` / `NEED_PLAN`、`send_fds` / `recv_fds` |
| `saver/persist.py`（新） | `persist_host_buffer(...)`（含 `blobs` 与 `_clear_padding`），从 `api.persist_snapshot` 抽出并由同步路径共用 |
| `saver/comm.py`（新，M3） | 节点独立通信转发层（纯 CPU）：树形门闸归约、树形布局预去重与覆盖审计、代际/提交广播、异常作废即时事件广播 |
| `saver/worker.py`（新） | 存储子进程主循环、`PDEATHSIG`、心跳、`STARTUP.cleanup`、存储侧上传协调器与 `GcWorker`（三类保护集） |
| `saver/client.py`（新） | `AsyncSaver` / `SaveHandle` / `ckpt-io` 线程 / `_reconcile` / 同轮次 `step` 单调检查 / 重启 / 熔断 |
| `api.py` | `persist_snapshot` 复用 `saver.persist`；实现 `save_async` / `start_saver` / `close_saver` 并导出 `__all__` |
| `commit/coordinator.py` | 抽出可复用的远端开代/上传/作废逻辑供存储侧 `worker.py` 复用，消除双状态机 |
| `storage/upload.py` | （M3）恢复路径的选版广播与加载确认切至 `saver/comm.py` 节点通信转发层，并联动恢复期 GC 保护 |
| `commit/gc.py` | `collect()` 与 `GcWorker` 支持动态 `protected_steps`（覆盖落盘 / 上传 / 恢复读取三类步数） |
| `async_/pinned.py` | `PinnedBuffer` 暴露 `offset` / `nbytes` 只读属性（如有需要） |
| `async_/d2h.py` | `CopyHandle` 增加 `add_done_callback()`（供 `ckpt-io` 事件驱动触发 `SNAP`） |
| `README.md` / `tests/sim/README.md` / `examples/e2e_sim.py` | 文档同步 + 异步演示阶段 |

---

## 11. 不变式

| # | 不变式 |
|---|---|
| I1 | `save_async` 同步段只做 `_reconcile` + `step` 单调校验 + plan（或树形审计）+ 门闸聚合 + `acquire` + 提交 D2H，与数据量 / 写盘速度 / 远端网络状态无关 |
| I2 | pinned 块只由训练线程在 `_reconcile` 时归还；`max_inflight` = 在飞代数；共享锁页内存专注显存权重搬运 |
| I3 | 存储进程与节点通信转发层中没有任何 CUDA 操作、不碰训练梯度通信、不碰训练侧状态机 |
| I4 | 布局走 `plan_id` 缓存，平时每代控制帧极小；权重数据面零 socket 拷贝 |
| I5 | 任何失败 / 崩溃都不产生带 `COMMIT` 的残缺版本 |
| I6 | `save_local` 与 `save_async().wait()` 产出的数据文件、`.metadata`、`GENERATION`、`COMMIT` 逐字节相同 |
| I7 | worker 死亡 / 卡死由 `ckpt-io` 线程在 `heartbeat_timeout` 内发现并重启，不依赖训练线程调用频率 |
| I8 | 重启后只删 `STARTUP.cleanup` 清单内的残目录 |
| I9 | 仅「L1+L2 齐、L3 缺」的尾部代由 `promote_remote_tails` 提升；`FencedError` 是终态不重试；任一卡上传失败经独立通信层即时广播止损 |
| I10 | 训练进程退出后不留孤儿 worker（`PDEATHSIG`）、不留可被恢复端看到的半份版本 |
| I11 | 索引以盘上为准，异步路径不回传 |
| I12 | 同一 `run_id` 内 `step` 严格单调递增；GC 绝不删除「落盘中 / 上传中 / 恢复读取中」以及跨轮次的版本目录 |

---

## 12. 测试矩阵

| 用例 | 守的性质 |
|---|---|
| `test_memfd_cross_process_visible`（M0） | 训练进程写 → worker `mmap` 读到同字节；基址 4096 对齐；`native.write_file` `O_DIRECT` 成功 |
| `test_async_returns_before_write` | `slow_write_ms=200`：返回耗时 ≪ 写盘耗时、`handle.done is False`（I1） |
| `test_second_snap_frame_is_small` | 连续两代：第 2 帧跳过 `PLAN` 下发（I4） |
| `test_sync_and_async_bytes_identical` | 数据文件（含存储侧写入的 `blobs` 与清零空隙）+ `.metadata` + `GENERATION` + `COMMIT` 与 `save_local` 逐字节一致（I6） |
| `test_async_gathered_tree_audit_and_run_id` | 树形预去重覆盖审计 + 指纹确认 + `run_id` 轮次隔离 + `step` 单调递增校验（I12） |
| `test_worker_killed_is_restarted_without_training_call` | 杀 worker 后**不调** `save_async`，`heartbeat_timeout` 内自动重启且 `worker_restarts == 1`（I7） |
| `test_stuck_worker_detected_by_heartbeat` | worker `SIGSTOP` → 超时被 `SIGKILL` + 重启 + 在途代 `FAIL` |
| `test_crash_loop_opens_circuit` | 每次启动即死 → 超过 `max_restarts` 熔断、`save_async` 抛 `SaverDeadError` |
| `test_training_killed_leaves_no_orphan` | 训练进程 `SIGKILL` → worker 1 s 内退出、无 `COMMIT`（I10） |
| `test_single_buffer_skips_then_forces` / `test_double_buffer_two_inflight` | 门闸与跨进程 buffer 生命周期（I2） |
| `test_gc_protects_persisting_uploading_and_recovering_steps` | 落盘中、上传中、恢复读取中的 step 均不被 GC 删除，且不跨 `run_id` 误删（I12） |
| `test_async_instant_invalidation_broadcast` | 某卡上传失败，经节点通信层即时广播 `INVALIDATE_EVENT`，同伴立刻中止上传而不必等待下一次门闸（I9） |
| `test_invalidation_before_local_commit_skips_upload` | 作废事件先于本地 L1 落盘到达时，落盘后查作废表直接跳过上传并解除保护 |
| `test_worker_crash_watchdog_compensates_invalidation` | 存储进程崩死来不及广播时，训练侧看门狗补偿广播 `INVALIDATE_EVENT` 令同伴立即止损 |
| `test_recovery_holds_gc_until_cluster_confirmed` | 启动恢复期间暂停/锁定 GC，直至树形全员加载复核通过后才释放保护并放行回收（I12） |
| `test_remote_outage_does_not_block_training` | 远端对象存储超时/断网期间，训练进程 `save_async` 同步段不受阻塞（I1/I3） |
| sim：`test_async_train_loop_matches_sync` | 每 3 步保存跑 12 步，最终恢复内容与同步版一致 |

---

## 13. 落地清单

### M0：探针（唯一可能推翻数据面的一步）
1. ✅ `tests/async_save/test_shm_probe.py`：`memfd_create` + `mmap` → `spawn` 子进程 `recv_fds` + `mmap` 读写字节一致。
2. ✅ 基址与块 offset 满足 `alignment`；`LocalStorage.write_view` 走 `native.write_file` 且 `_is_aligned()` 为真（`O_DIRECT` 路径）。
3. ✅ 记录真机待验项：`cudaHostRegister` 对 `memfd` 内存的可用性及与 `O_DIRECT` 的兼容性（见 `tests/async_save/test_shm_probe.py` 与 `saver/shm.py`）。

### M1：最小跨进程（本地层）
4. ✅ `async_/d2h.py`：`CopyHandle.add_done_callback()`；`async_/pinned.py`：必要的属性补齐（`offset` / `nbytes`）。
5. ✅ `saver/shm.py`：`ShmSegment` / `ShmBuffer` / `ShmPinnedPool`。
6. ✅ `saver/protocol.py`：帧编解码 + `send_fds` / `recv_fds`。
7. ✅ `saver/persist.py`：抽出 `persist_host_buffer(...)`（承担 `blobs` 与 `_clear_padding`），`api.persist_snapshot` 复用它。
8. ✅ `saver/config.py` + `saver/worker.py` + `saver/client.py`：`spawn`、`PDEATHSIG`、`ckpt-io`、`SaveHandle`、`_reconcile`、`step` 单调校验、`close`。
9. ✅ `api.py`：`save_async` / `start_saver` / `close_saver`。
10. ✅ M1 本地层单元测试（`tests/async_save/test_save_async_local.py`：含 `O_DIRECT` 逐字节比对、`blobs`、空隙清零、`run_id`、`GENERATION`）。

### M2：可靠性
11. ✅ 心跳（`PROGRESS`）+ 看门狗（`select` 超时检测）。
12. ✅ 退避重启 + 熔断 + `SaverDeadError` + `on_worker_dead="fallback_sync"`。
13. ✅ `STARTUP.cleanup` 与 `_discarded` 清单。
14. ✅ M2 故障注入用例（`tests/async_save/test_save_async_faults.py`）。

### M3：节点独立通信转发层、存储侧上传协调与 GC 三类保护
15. ✅ `saver/comm.py`：实现节点级独立纯 CPU 通信转发层（树形门闸归约、树形预去重布局覆盖审计 + 指纹广播、代际/提交异步广播、异常作废即时事件广播）。
16. ✅ 将远端开代、上传、即时取消与全局提交迁入存储进程侧，经 `S3Config` 跨进程重建远端连接；并将现有恢复流程（选版广播 + 全员加载确认 + 恢复期保护）迁至 `saver/comm.py` 统一收口。
17. ✅ `commit/gc.py`：`collect()` 与 `GcWorker` 支持动态 `protected_steps`（覆盖落盘中 / 上传中 / 恢复读取中），对齐 R4/R16a 参数与 `run_id` 边界。
18. ✅ M3 联合用例（`tests/async_save/test_communication.py`：即时作废止损、远端断网不阻塞训练、三类保护集与 `promote_remote_tails` 联合回归）。

### M4：可选优化
19. ⏳ `drain_on_parent_death`（含占用标记协议）。
20. ⏳ 共享内存严格只读 + 存储侧分段追加写流（将 `blobs` 写入与空隙清零彻底留在写盘流中）。
21. ⏳ `memfd` 头部「每代状态字」快路径；跨进程上传限速（单机统一排班/令牌桶）；真机 `cudaHostRegister` 路径。
22. ⏳ `TensorMeta.validate` 重叠检查优化与索引紧凑化。

### 文档同步
23. ✅ `README.md`、`tests/sim/README.md`、`examples/e2e_sim.py`、`docs/README.md` 状态同步为已实现。
