# 03 · Prefill / Decode 的顺序与等待

> 实验环境：Qwen3.5-0.8B，单卡 RTX 5070 12GB
> 数据：conc 16，64 请求，ISL 512，OSL 64，`random-ids` + `--tokenize-prompt`
> 服务端：`--decode-log-interval 1`（每个 decode step 都打日志）

本文回答：**prefill 和 decode 谁先谁后、为什么请求要等、TTFT 和 ITL 的尖峰从哪来。**

---

## 1. 怎么还原调度时间线

服务端在 `--decode-log-interval 1` 下会为每个 batch 打一行：

```
[21:48:50] Prefill batch, #new-seq: 4, #new-token: 2048, ... #running-req: 1, #queue-req: 7, ...
[21:48:51] Decode batch,  #running-req: 16, ... cuda graph: False, gen throughput (token/s): 3118.8, #queue-req: 0
```

把 `Prefill batch` 和 `Decode batch` 按时间排序，就得到 scheduler 的决策序列。字段含义见文档 01 第 6 节。

---

## 2. 实测时间线（conc 16 / 64 请求 / ISL 512 / OSL 64）

一轮 wave 的压缩序列：

```
queue=11 ──prefill 1 seq (512 tok)──► running=1
         ──prefill 4 seq (2048 tok)──► running=5,  queue=7
         ──prefill 4 seq (2048 tok)──► running=9,  queue=3
         ──prefill 4 seq (2048 tok)──► running=13, queue=0
         ──prefill 3 seq (1536 tok)──► running=16
         ──decode × 64 步 (bs=16)──► 全部完成
         ──释放 16 个 slot，下一 wave 重复
```

统计（4 个 wave 合计）：

- 24 个 prefill batch，`new_token` 分布 `{2048:13, 1536:4, 1024:1, 512:6}`。
- 352 个 decode step，`#running-req` 分布 `{1:32, 7:64, 16:256}`（1 和 7 包含 warmup/上一轮残留）。
- decode 期间 `#queue-req` 为 0；prefill 期间 `#queue-req` 从 11 降到 0。

### 2.1 为什么是“先一串 prefill，再连续 decode”

两个原因叠加：

1. **Scheduler 的优先级是 prefill 优先**：`get_next_batch_to_run` 里只要有新的 prefill batch 就返回它（`scheduler.py:3130`）。
2. **本 workload 的输出长度完全相同**（OSL=64）：一个 wave 的 16 个请求几乎在同一 decode step 结束，所以它们同时退出 running batch，下一 wave 的请求同时涌入队列，又形成一整串 prefill。

这是 `random-ids` 固定长度的**人造 wave 现象**，不是所有真实负载的普遍规律。真实业务里输出长度不同，请求会陆续完成，prefill 会持续插入到 decode 之间。

---

## 3. TTFT 由什么组成

客户端测到的 TTFT（`serving.py:749`）从 POST 发出开始，到第一个带 text 的流式 chunk 到达：

```
TTFT = 客户端网络
     + 服务端 tokenize（随机 ids 基本为 0）
     + waiting_queue 排队时间        ← 主要部分
     + prefill 计算（含 chunked）
     + 首个 decode step
     + 流式响应传回
```

实测 conc 16：

- mean TTFT = 124.9 ms，p95 = 194.6 ms。
- prefill 本身只有几毫秒量级（GPU 上 2048 token 的 prefill 远小于 10ms）。
- 所以 **TTFT 的主要成分是排队**：等 slot、等前面的 prefill batch、等 prefill 优先级让出的调度机会。

### 3.1 三类排队

| 类型 | 触发条件 | 表现 |
|---|---|---|
| 等 running slot | `#running-req` 达到 `max_running_requests` 或客户端信号量 | 请求留在 `waiting_queue` |
| 等 prefill 预算 | 队列里请求多，`chunked_prefill_size=2048` 一次只能进 4 个 512-token 请求 | `#queue-req` 逐步下降 |
| 等 prefill 优先级 | 新 prefill 批次插在 decode 前面 | 已 prefill 的请求首个 decode token 被推迟 |

第 3 类在日志里表现为：`prefill 1 → prefill 4 → prefill 4 → ...` 全部跑完，才开始第一串 decode。先被 prefill 的请求虽然已经进入 running，但要等后面的 prefill 批次结束才能拿到第一个 decode token。

### 3.2 一个具体的估算

- 一个 wave 有 16 个请求，分 5 个 prefill batch（1 + 4 + 4 + 4 + 3）。
- 第一个请求的 TTFT 近似 = 自己的 prefill + 后面 4 个 prefill batch 的时间 + 首个 decode step。
- 最后一批请求的 TTFT 近似 = 排队等前 4 批 prefill 的时间 + 自己的 prefill + 首个 decode step。
- 因此同 wave 内 TTFT 分布较宽（p95 194.6ms vs mean 124.9ms）。

---

## 4. Decode 的等待与 ITL 尖峰

### 4.1 正常 decode

- 队列为空时，scheduler 每个 event loop 迭代跑一个 decode step。
- 一个 decode step 的 GPU 时间和 batch size 强相关：bs=16 时约 5~10ms（取决于 graph/eager，见文档 05）。

### 4.2 尖峰从哪来

实测 conc 16：mean ITL 3.65ms（conc4 graph 配置）~10.80ms（conc16 默认 max_bs=8），但 **max ITL 171ms**。可能来源：

1. **prefill 优先级**：新请求涌入时，scheduler 连续跑多个 prefill batch，已经 running 的请求的 decode step 被推迟。
2. **wave 切换**：一批请求同时结束、下一批同时 prefill，边界处有调度/队列处理开销。
3. **CUDA graph 回退**：bs=16 eager 时每个 kernel 单独 launch，CPU 调度开销和间隙显著增大（文档 05 的 A/B 数据）。
4. **首 token/尾 token 的流式 chunk 边界**：客户端 ITL 是 chunk 间隔，服务端 batch 切换也会体现为间隔。

当前数据不足以把 171ms 精确归因到某一个原因。要精确定位，需要：

- 服务端 `--log-requests` + 请求级时间戳；
- 或 `--enable-metrics` 暴露 request time stats；
- 或 token 级 trace（torch profiler 抓单请求）。

### 4.3 减少尖峰的方向

| 方向 | 参数/机制 | 代价 |
|---|---|---|
| prefill 与 decode 混批 | `--enable-mixed-chunk`（`is_mixed_chunk`） | 实现/精度复杂度上升；当前 server 未开 |
| 减少单批 prefill token | 调小 `--chunked-prefill-size` | prefill 批次数增加，吞吐下降 |
| 增大 CUDA graph 覆盖 | `--cuda-graph-max-bs-decode 16+` | 少量 graph 显存（见文档 05） |
| 限制并发 | 客户端/服务端限制 `max_running_requests` | 牺牲吞吐换延迟稳定性 |

> 注意：这些是调参方向，不是本次实测已经验证的结论；需要单独做 A/B。

---

## 5. Retraction（KV 不够时的等待）

`update_running_batch` 每一步都会 `check_decode_mem()`（`scheduler.py:3497`）：

- KV 不够时调用 `batch.retract_decode()`，把部分请求退回 waiting queue。
- 被退回的请求需要重新 prefill，TTFT 会大幅变差；日志会打印：

```
KV cache pool is full. Retract requests. #retracted_reqs: ..., #new_tokens_gained: ...
```

本次 sweep（并发 ≤32，ISL+OSL=576）远低于 328K token 容量，**没有触发 retraction**。只有把并发或长度推到 KV 容量边缘才会看到。

---

## 6. 结论

1. Scheduler 的优先级是 prefill 优先；新请求多时会先连续跑 prefill，再跑 decode。
2. 固定长度压测会产生整齐的 wave；真实可变长度负载中 prefill/decode 会持续交错。
3. conc 16 的 TTFT 124.9ms 主要花在排队（等 slot、等 prefill 预算、等 prefill 优先级），不是 prefill 计算。
4. Max ITL 171ms 的尖峰与 prefill 突发、wave 切换、CUDA graph 回退相关；要精确定位需要请求级/token 级 trace。
5. 当前负载没有触发 retraction；KV 真不够时服务端会 retract 请求并重新 prefill。
