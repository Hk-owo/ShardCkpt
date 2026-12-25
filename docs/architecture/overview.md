# ShardCkpt 总体架构设计

本文档描述 ShardCkpt 的系统目标、模块分层、端到端数据面/控制面流程、持久化存储格式规范与核心不变量，作为全仓设计文档的总览入口。

---

## 1. 设计目标与核心约束

| 维度 | 目标与保证 |
|---|---|
| **低训练阻塞** | 异步路径下训练线程仅承担门闸裁决与 D2H 提交；空隙清零、小状态打包、CRC-32C、本地落盘、远端上传与 GC 全部在独立纯 CPU 存储进程完成 |
| **强原子一致性** | 任意时刻发生崩溃（`SIGKILL` / 断网 / 写盘失败），恢复端只看到完整且校验通过的已提交版本，绝不返回半份或跨代混血数据 |
| **弹性 Resharding** | 分片原样落盘并记录全局坐标，恢复端支持更改并行拓扑（如 TP 2 → TP 4）按需重切分求交加载，格式不绑定特定训练框架 |
| **端到端完整性** | 本地分片与小状态按块校验 CRC-32C，提交点记录 `.metadata` 长度与 CRC-32C，对象存储侧叠加服务端 CRC32 校验，发现静默损坏即 fail-closed |
| **多写者安全与空间有界** | 远端通过单点 `step_N/STATUS` CAS 实现代际隔离与写者 fence；GC 无租约/TTL 即可安全回收本地冗余、远端残代与超窗旧版本 |
| **无 GPU / 无外置 S3 可测** | 通过 `MockCudaBackend`、`tests/s3_stub.py`、纯 Python IO 回退与 `ThreadedCollective`/`NodeComm` 在普通 Linux 机器上覆盖完整生命周期与故障注入 |

---

## 2. 分层架构与依赖关系

ShardCkpt 严格遵循自底向上的单向依赖分层，由顶层 [`api.py`](../../api.py) 串联对外接口：

```mermaid
flowchart TD
    API["api.py（统一对外入口）"]

    API --> SAVER["saver/（异步保存三层分离：client / worker / comm / shm / persist）"]
    API --> COMMIT["commit/（本地 COMMIT / 单点 STATUS CAS / GC / 协调器）"]
    API --> STORAGE["storage/（LocalStorage / S3Storage / 读闭环 / 上传恢复 / CRC）"]
    API --> ASYNC["async_/（DeviceBackend / D2HStream / PinnedBufferPool / SnapshotManager）"]
    API --> ADAPTERS["adapters/（DTensor 适配；megatron / stateful 规划中）"]

    SAVER --> COMMIT
    SAVER --> STORAGE
    SAVER --> ASYNC
    SAVER --> PLANNER["planner/（纯函数保存/读取计划、去重、对齐、求交、窗口化）"]

    COMMIT --> STORAGE
    COMMIT --> DIST["dist/（集合通信协议：all_reduce / gather / scatter / broadcast）"]
    ASYNC --> DIST
    STORAGE --> PLANNER
    STORAGE --> NATIVE["native/ → ckpt_native（pybind11）→ ckpt_core（C++ io_uring / O_DIRECT）"]
    ADAPTERS --> PLANNER

    PLANNER --> CORE["core/（纯数据结构与异常：Region / Interval / CheckpointIndex / Device）"]
    STORAGE --> CORE
    COMMIT --> CORE
    ASYNC --> CORE
    DIST --> CORE
```

### 各层职责边界

| 层 | 目录 / 文件 | 职责与边界约束 |
|---|---|---|
| **核心数据结构** | `core/` | 纯数据结构与异常体系（`CheckpointError` 及其子类），零 IO、零通信、零框架依赖 |
| **纯函数规划层** | `planner/` | `SavePlan` / `LoadPlan` / `targets_for_layout`；不碰磁盘、不碰网络、不碰 GPU |
| **框架适配层** | `adapters/` | 将训练框架张量（如 FSDP2 `DTensor`）通过鸭子类型翻译为全局坐标 `ShardSource` |
| **设备与快照层** | `async_/` | 设备后端抽象、D2H 拷贝流、常驻锁页内存池、快照状态机与跨 rank 一致门闸 |
| **集合通信抽象** | `dist/` | 同步路径使用的 `Collective` 协议、`SingleRankCollective` 与同进程 `ThreadedCollective` |
| **本地原生内核** | `include/`、`src/`、`bindings/`、`native/` | C++20 `io_uring` + `O_DIRECT` 本地读写内核与 `pybind11` 零拷贝绑定；未构建时自动回退纯 Python |
| **存储与校验层** | `storage/` | `StorageBackend` / `ConditionalBackend` 协议、`LocalStorage`、`S3Storage`、分块 CRC-32C、本地读闭环与 S3 上传/恢复闭环 |
| **提交与治理层** | `commit/` | 本地 L1 `COMMIT`、远端 `STATUS` v3 代际 CAS 状态机、无租约 GC 与有界保留、嵌入式协调器 `CommitCoordinator` |
| **异步保存引擎** | `saver/` | 训练进程客户端（`client.py`）、纯 CPU 存储子进程（`worker.py` / `persist.py`）、`memfd` 共享内存池（`shm.py`）、节点级树形通信转发层（`comm.py`） |
| **分层存储（规划）** | `tiers/` | 节点间副本与多级分层恢复（当前占位，见 [roadmap.md](roadmap.md)） |
| **统一入口** | `api.py` | 串联各层，暴露 `save_local` / `load_local` / `load` / `start_saver` / `save_async` / `close_saver` / `begin_upload` / `upload_local` / `finalize_upload` / `load_object` / `load_checkpoint` / `gc_local` / `retain_remote_versions` |

---

## 3. 端到端数据面与控制面流程

### 3.1 同步本地保存与恢复（`save_local` / `load_local`）

```text
保存（save_local）:
  ShardSource / tensors
    → prepare_save_plan（local 去重对齐 或 gathered 跨 rank 全局审计）
    → SnapshotManager.trigger（all_reduce(MAX) 跨 rank 门闸裁决 + 租用对齐 pinned 块）
    → D2HStream 异步搬运显存张量至 pinned buffer
    → persist_host_buffer（写 blobs + 清零对齐空隙 + 分块 CRC-32C + 索引自检）
    → LocalStorage.write_view（tmp → O_DIRECT/io_uring 顺序写 → fsync → rename → dir fsync）
    → .metadata（原子落盘）→ [GENERATION] → COMMIT（L1 原子提交）→ 归还 pinned 块

恢复（load_local / load）:
  open_version（扫描最大带 COMMIT 的 step + 校验 .metadata 字节数与 CRC-32C）
    → targets_for_layout（按新 tp / tp_rank / shard_dims 构造目标区域）
    → build_load_plan（逐维求交 + 相邻合并 + 覆盖校验 + 窗口切分）
    → crc_read_units（按索引 CRC 块切分与扩读合并）
    → LocalStorage / native 批量读入 staging buffer → 逐块 CRC-32C 校验
    → 按 CopySpan 拷入目标 host 数组 → H2D → Device Tensor
```

### 3.2 异步三层分离保存与远端上传（`save_async` + `saver/`）

```mermaid
sequenceDiagram
    participant T as 训练进程（GPU）
    participant C as 节点通信层（纯 CPU）
    participant W as 存储子进程（纯 CPU）
    participant L as 本地磁盘（NVMe）
    participant S as 对象存储（S3）

    T->>C: GATE_REDUCE（树形 all_reduce MAX）
    C-->>T: 全局一致裁决（START / SKIP / FORCE_WAIT）
    T->>T: D2H 拷贝权重至 memfd 共享锁页内存
    T->>W: AF_UNIX 控制帧 PLAN（仅变更时）+ SNAP（零拷贝）
    Note over T: 立即返回 SaveHandle，继续下一步训练

    W->>L: 填 blobs / 清空隙 / 算 CRC-32C / O_DIRECT 写数据 → .metadata → L1 COMMIT
    W-->>T: DONE（训练主线程 _reconcile 归还共享块）

    par 主节点异步开代 & 广播
        W->>S: CAS PUT step_N/STATUS（推进 active 代际）
        W->>C: GEN_BROADCAST
        C-->>W: 全集群存储进程收到代际号
    end

    W->>L: 补写本地 GENERATION 标记
    W->>S: PUT If-None-Match 数据对象 / .metadata / L2 rank_r/COMMIT
    W->>S: 主节点 list 验证全员 L2 → CAS PUT step_N/STATUS.committed（L3）
    W->>C: COMMIT_BROADCAST（淘汰旧步在途上传，触发旧代清理与有界保留）
```

> 任意节点失败时，存储进程（或训练侧看门狗）经节点通信层立即发送 `INVALIDATE_EVENT` 实时广播止损，全集群当场中止上传并解除该步 GC 保护。

### 3.3 远端恢复与本地热副本优先（`load_checkpoint`）

1. **选版与尾巴提升**：rank 0 在当前 `run_id` 前缀下扫描远端 `step_N/STATUS`，按需执行 `promote_remote_tails` 将「全员 L2 齐备、仅缺 L3」的尾部代际合法提升，生成候选 `(step, generation)` 倒序列表并广播全员。
2. **热副本核对**：各 rank 比对本地 `step_N/GENERATION` 与锁定目标代际；命中且本地索引/文件完整则直读本地热副本（零下载）；缺失或损坏则自动告警清理并回落远端下载（单文件原子落盘 + 指数退避重试 + CRC 失败定向重下 1 次）。
3. **全员复核与统一回退**：全员对加载状态码（`0=成功 / 1=版本损坏可回退 / 2=致命错误`）执行 `all_reduce(MAX)`，确保所有 rank 要么一致进入训练，要么一致回退到下一候选版本或一致退出。

---

## 4. 持久化存储布局与格式规范

### 4.1 目录与对象键布局

```text
本地存储（每 rank 独立根目录，支持 run_id 轮次隔离）：
<local_root>/[<run_id>/]
└── step_42/
    ├── __3_0.distcp                 数据文件：分片与小状态按 4096B 对齐紧凑排列
    ├── .metadata                    JSON v1：本 rank（或合并后）分片坐标与分块 CRC-32C
    ├── GENERATION                   JSON v1（可选）：本地热副本绑定的远端代际标记
    └── COMMIT                       JSON v2（L1）：step、.metadata 字节数与 CRC-32C、文件清单

远端对象存储（全集群共享前缀，支持 run_id 轮次隔离）：
<prefix>/[<run_id>/]
└── step_42/
    ├── STATUS                       JSON v3（唯一控制点）：active（写权）+ committed（L3 权威）
    └── gen_0003-1f3a9c2b/           单次保存尝试的物理隔离代际前缀
        ├── rank_0/
        │   ├── __0_0.distcp         分片数据（>64 MiB 自动走 multipart + Complete 条件写）
        │   ├── .metadata            该 rank 的分片索引
        │   └── COMMIT               JSON v2（L2）：step / rank / generation / seq / metadata 摘要 / files
        └── rank_1/...
```

### 4.2 核心元数据格式版本

| 文件 / 对象 | 格式版本 | 关键字段 | 强不变量 |
|---|---|---|---|
| `.metadata` | `FORMAT_VERSION = 1` | `format_version`, `step`, `saved_layout`, `tensors{fqn: {global_shape, dtype, shards[]}}`, `bytes{name: {file, byte_offset, length, crc_chunk_bytes, crc32c_chunks}}` | 所有 key 为安全相对路径；读到高于当前版本的 `format_version` 直接报错 |
| 本地 `COMMIT`（L1） | `COMMIT_FORMAT_VERSION = 2` | `format_version`, `step`, `metadata{file, bytes, crc32c}`, `files{name: size}` | 最后原子 rename 写出；恢复前必校长度与 CRC-32C |
| 本地 `GENERATION` | `GENERATION_FORMAT_VERSION = 1` | `format_version`, `step`, `generation`, `run_id` | 仅用于热副本与集群锁定代际的同一性核对 |
| 远端 `rank_r/COMMIT`（L2） | `format_version = 2` | `format_version`, `step`, `rank`, `generation`, `seq`, `metadata{bytes, crc32c}`, `files{name: size}` | 三坐标 `(step, rank, generation)` 全断言；写 L2 前必须通过 `STATUS.active` fence 检查 |
| 远端 `STATUS`（L3） | `STATUS_FORMAT_VERSION = 3` | `format_version`, `step`, `active{generation, seq, writer, ranks}`, `committed{generation, seq, writer, ranks, layout} \| null` | 仅通过 `If-None-Match` / `If-Match` CAS 修改；`committed == null` 不可恢复 |

---

## 5. 系统级核心不变量

1. **三层提交递增**：本地 L1 放开上传 → 远端 L2 放开本地冗余回收 → 远端 L3（`STATUS.committed`）放开全局恢复与 `superseded` 判定。系统无 `latest` 指针（见 [ADR-0001](../adr/0001-no-latest-pointer-and-three-tier-commits.md)）。
2. **代际物理隔离与单点线性化**：不同保存尝试永不共享数据/索引 key；`active` 与 `committed` 共享同一 `STATUS` 对象的 `ETag`，彻底消除跨 key 并发提交窗口（见 [ADR-0002](../adr/0002-single-status-cas-and-generation-fencing.md)）。
3. **跨 rank 强一致门闸**：任一 rank 资源不足则全体一致 `SKIP` / `FORCE_WAIT`，通信超时 fail-closed 全体放弃，杜绝半边进 collective 死锁（见 [ADR-0004](../adr/0004-all-reduce-max-snapshot-gate.md)）。
4. **同步段 O(1) 隔离**：异步路径下训练线程不碰磁盘 IO、不碰远端网络、不执行空隙清零与 CRC 计算（见 [ADR-0005](../adr/0005-three-tier-async-saver-and-memfd-dataplane.md)）。
5. **Fail-Closed 默认安全**：端点不支持条件写拒绝写入；CRC 校验失败在吐出数据前抛 `ChecksumError`；远端不可达或 `STATUS` 损坏时 GC 整体跳过绝不盲删。
6. **单轮次严格单调与轮次隔离**：同一 `run_id` 内 `step` 严格递增；回滚重训切换新 `run_id` 隔离旧分支，GC 绝不跨轮次删除（见 [ADR-0009](../adr/0009-run-id-isolation-and-monotonic-steps.md)）。
7. **AST 静态架构守卫**：上述分层依赖、零 `torch` 依赖、SDK 封装边界（`boto3`/`google_crc32c`）、异步三层隔离、无 `latest` 指针残留与模块顶层导入无环图（DAG）均由 [`tests/test_architecture_ast.py`](../../tests/test_architecture_ast.py) 通过 Python AST 在每次 CI 中强制校验（`pytest -m arch`）。
