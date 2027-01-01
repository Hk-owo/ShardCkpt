# ADR-0005：异步保存采用三层分离架构与 `memfd + SCM_RIGHTS` 零拷贝数据面

- **状态**：Accepted
- **日期**：2026-12-20
- **关联文档**：[`docs/design/save-async.md`](../design/save-async.md)
- **关联代码**：`saver/client.py`、`saver/worker.py`、`saver/comm.py`、`saver/shm.py`、`saver/persist.py`、`saver/protocol.py`

## 背景（Context）

同步 `save_local` 会让训练进程承担空隙清零、小状态打包、CRC-32C 计算、磁盘落盘与 S3 上传，带来明显训练停顿。如果简单地在训练进程内启 Python 后台线程：

1. JSON 序列化、分块循环清零上万个对齐空隙、CRC 计算与 boto3 上传会持续与训练主线程争抢 Python GIL 和 CPU，引发多卡同步训练的木桶抖动；
2. 若将远端开代、上传协调与 `CommitCoordinator` 寄居在训练进程中，远端网络抖动会反噬训练主线程，且复用训练 GPU 梯度通信组容易造成控制面与梯度流互相阻塞；
3. 跨进程传递数 GB 权重若走 socket 会产生严重的拷贝与序列化开销，而依赖 `/dev/shm` 则经常受容器默认 64 MiB 限额卡死。

## 决策（Decision）

1. **三层彻底解耦架构**：
   - **训练进程（纯生产者，每卡一个，持有 GPU）**：只做门闸、D2H 搬运显存权重进共享锁页内存、维护 `SnapshotManager` 与共享块所有权（`_reconcile` 仅由训练线程调用，无锁）。绝不碰磁盘、绝不碰远端网络、绝不做空隙清零和 `blobs` 填充。
   - **存储子进程（纯消费者，每卡一个 `spawn` 纯 CPU 进程）**：包办对齐空隙清零、`blobs` 写入、CRC-32C、本地原子落盘（复用 `saver/persist.py:persist_host_buffer`，结构上保证与 `save_local` 逐字节一致）、远端开代与上传协调、以及带三类动态保护集的 `GcWorker`。通过 `PR_SET_PDEATHSIG` 防止训练死后遗留孤儿进程。
   - **节点独立通信转发层（纯 CPU，每物理机一个 `NodeCommServer`）**：对内连本机训练与存储进程，对外以静态平衡多叉树互联，与 GPU 训练梯度通信完全物理隔离；按消息类别分化路由（树形 `GATE_REDUCE` / 树形预去重 `PLAN_AUDIT` / 单向异步 `GEN_BROADCAST` & `COMMIT_BROADCAST` / 事件驱动即时 `INVALIDATE_EVENT` 止损）。
2. **`memfd_create + mmap + SCM_RIGHTS` 零拷贝数据面**：
   - 匿名内存文件不受 `/dev/shm` 限额限制，页对齐基址 + 4096 块偏移满足 `O_DIRECT` 要求；权重字节全程零 socket 拷贝，控制面走 `AF_UNIX` 长度前缀 JSON 帧，并以 `plan_id` 增量缓存布局（稳态单帧 < 1 KiB）。
3. **独立 `ckpt-io` 线程看门狗与熔断**：
   - 心跳（`PROGRESS`）与超时强杀重启在独立 IO 线程完成，不依赖训练调用频率；作废不重放（权重已演进），连续崩溃超限熔断抛 `SaverDeadError`（支持可选 `fallback_sync`）。
4. **跨 `spawn` 仅传静态 `S3Config`**：避免 pickle `boto3` 客户端，在存储子进程内重建远端连接。

## 备选方案（Alternatives Considered）

- **训练进程内多线程异步保存**：受 Python GIL、CPU 抢占与远端故障传播影响，无法实现真正的训练隔离。
- **使用 `multiprocessing.shared_memory`（`/dev/shm`）**：容器环境 `/dev/shm` 默认容量过小且崩溃后易遗留具名共享内存文件；`memfd` 随 fd 关闭自动由内核回收。
- **跨节点控制面采用 Ring（环形）拓扑**：检查点控制面以小消息低延迟和可分治压缩的布局审计为主，树形延迟为 $O(\log N)$ 且天然支持逐层预去重，优于环形的 $O(N)$ 跳数。

## 后果与权衡（Consequences）

### 正向收益
- 训练同步段耗时仅取决于门闸与 D2H，彻底与磁盘速度和 S3 网络波动解耦。
- 突发上传失败经 `INVALIDATE_EVENT` 实时广播当场止损，无需干等下一次保存门闸搭便车。
- 跨机连接扇出按物理机卡数缩小一个量级。

### 代价与风险
- 引入了跨进程协议、看门狗重启与多进程并发竞态（如作废先于 L1 到达、worker 崩死补偿广播），复杂度高于进程内线程。
- Linux 专属特性（`memfd_create`、`SCM_RIGHTS`、`PR_SET_PDEATHSIG`），非 Linux 平台仅可使用同步路径。

### 缓解措施 / 验证方式
- `tests/async_save/test_shm_probe.py`（M0）、`tests/async_save/test_save_async_local.py`（M1，含与 `save_local` 逐字节一致校验）、`tests/async_save/test_save_async_faults.py`（M2，含 `SIGSTOP`/熔断/无孤儿进程）、`tests/async_save/test_communication.py`（M3，含四类并发竞态与保护集）全量验证。
