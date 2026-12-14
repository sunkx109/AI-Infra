# 01 · Scheduler 调度机制

> 实验环境：Qwen3.5-0.8B，单卡 RTX 5070 12GB
> 服务端参数：`--context-length 32768 --mem-fraction-static 0.80 --disable-radix-cache --cuda-graph-backend-decode full`
> 代码版本：`/home/sunkx/sglang`，commit e161bd126

本文回答：**一次 benchmark 期间，scheduler 是如何决定每一步跑 prefill 还是 decode、如何组 batch、什么时候排队等待的。**

---

## 1. 请求从进入到调度的路径

```
client (bench)
  │ HTTP /generate
  ▼
TokenizerManager  ──tokenize──►  IPC (ZMQ)  ──►  Scheduler
                                                    │
                                                    ├─ waiting_queue（等 prefill）
                                                    ├─ running_batch（decode 中）
                                                    └─ TP Worker → GPU forward
```

- `TokenizerManager` 负责 tokenize、请求排队与输出 detokenize。
- `Scheduler` 是单线程 event loop，所有 batch 决策都在这里做（`python/sglang/srt/managers/scheduler.py`）。
- 单个 TP rank 时就是 1 个 scheduler；多 TP 时 TP 0 负责调度，其余 rank 跟随。

关键代码位置：

| 逻辑 | 位置 |
|---|---|
| 普通 event loop | `scheduler.py:1721 event_loop_normal` |
| overlap event loop（默认） | `scheduler.py:1756 event_loop_overlap` |
| 选下一个 batch | `scheduler.py:3021 get_next_batch_to_run` |
| 组 prefill batch | `scheduler.py:3163 get_new_batch_prefill` → `PrefillAdder` |
| 更新 decode batch | `scheduler.py:3487 update_running_batch` |
| prefill 准入策略 | `python/sglang/srt/managers/schedule_policy.py:504 PrefillAdder` |

---

## 2. Event loop

### 2.1 普通模式

```python
while True:
    recv_reqs = recv_requests()          # 收新请求
    process_input_requests(recv_reqs)    # 放进 waiting_queue
    plan = get_next_batch_to_run(running_batch, last_batch)
    batch = plan.batch_to_run
    if batch:
        result = run_batch(batch)        # 同步：GPU 跑完才返回
        process_batch_result(batch, result)
```

### 2.2 Overlap 模式（默认）

```python
while True:
    recv_reqs = recv_requests()
    plan = get_next_batch_to_run(...)
    batch = plan.batch_to_run
    if not disable_overlap_for_batch:
        pop_and_process()                # 处理上一层 batch 的结果
    if batch:
        batch_result = run_batch(batch)  # 异步 launch，不等 GPU
        result_queue.append((batch.copy(), batch_result))
```

- GPU 在跑当前 batch 时，CPU 可以准备下一层 batch、处理上一层的采样结果，减少气泡。
- 连续两个 prefill batch 之间会关闭 overlap（`SGLANG_DISABLE_CONSECUTIVE_PREFILL_OVERLAP`），优先优化 TTFT：`scheduler.py:1830 is_disable_overlap_for_batch`。
- 可以用 `--disable-overlap-schedule` 关闭整个 overlap 机制（当前 server 没加这个参数）。

---

## 3. `get_next_batch_to_run`：每一步的核心决策

按顺序做这些事（`scheduler.py:3021`）：

1. **合并上一层的 prefill 结果到 running_batch**
   上一层的 prefill 请求跑完后，会从 `last_batch` 合并进 `running_batch`，成为下一层 decode 的输入。
2. **尝试组新的 prefill batch**
   `get_new_batch_prefill(running_batch)` 从 `waiting_queue` 里按策略挑请求。
3. **有 prefill 就先跑 prefill**
   ```python
   if new_batch is not None:
       ret = new_batch          # 优先 prefill
   else:
       running_batch = update_running_batch(running_batch)
       ret = running_batch      # 否则 decode
   ```
   所以 scheduler 的优先级是：**能做 prefill 就做 prefill，做不了再 decode**。
4. **两边都没有就 idle**，进入 `on_idle()`。

注意：这并不意味着 prefill 会一直饿死 decode。`get_new_batch_prefill` 有准入预算，预算用完/队列空就返回 `None`，下一步就自然去 decode。

---

## 4. Prefill 准入：`PrefillAdder`

### 4.1 先看几个硬条件（`scheduler.py:3208`）

```python
if (running_batch.batch_is_full or len(waiting_queue) == 0) and chunked_req is None:
    return None
```

- `waiting_queue` 为空 → 没有可 prefill 的请求。
- `running_batch.batch_is_full` → 上一次已经判定 batch 满了。
- `chunked_req` 是“上次没 prefill 完、被切块”的请求，存在时即使队列空也要继续。

### 4.2 可分配请求数

```python
def get_num_allocatable_reqs(running_bs):
    res = pp_max_micro_batch_size - running_bs
    res = min(res, req_to_token_pool.available_size())
    return res
```

- `pp_max_micro_batch_size` 默认等于 `max_running_requests`（这里是 184）。
- `req_to_token_pool.available_size()` 在 hybrid GDN 模型上会被 **mamba state slot** 限制（见文档 02）。
- 返回 ≤0 时置 `batch_is_full = True`，本层不再 prefill。

### 4.3 Token 预算（`PrefillAdder.__init__`）

```python
PrefillAdder(
    rem_input_tokens=self.max_prefill_tokens,        # 默认 16384
    rem_chunk_tokens=chunked_prefill_size,           # 默认 2048
    max_running_requests=self.max_running_requests,  # 184
    max_prefill_bs=int(self.max_prefill_bs),         # 动态上限
    ...
)
```

每个请求进来时依次检查（`add_one_req`）：

- 请求数是否超过 `prefill_max_requests`（若有设置）。
- 输入 token 是否超过 `rem_input_tokens`（`max_prefill_tokens`）。
- 本批新 token 是否超过 `rem_chunk_tokens`（`chunked_prefill_size`）。
- KV pool 是否还有足够空间（`rem_total_tokens`）。
- mamba slot 是否还有空间（hybrid 模型）。

### 4.4 为什么每批正好 2048 token

实测（conc 16，ISL 512）：

```
new_token 分布：{2048: 13 批, 1536: 4 批, 1024: 1 批, 512: 6 批}
new_seq  分布：{4: 13 批, 3: 4 批, 2: 1 批, 1: 6 批}
```

- `chunked_prefill_size=2048` 是单批新 token 的硬上限。
- 512 token/请求 → 每批最多 4 个（4×512=2048）。
- 只剩 3/2/1 个可准入时，批大小自然下降。
- `max_prefill_tokens=16384` 更高，但先被 2048 的 chunk 预算卡住。

### 4.5 Chunked prefill

- 单个请求的 prompt 超过 2048 token 时，会被切成多个 chunk，跨多个 scheduler 迭代 prefill。
- 未完成的请求记在 `self.chunked_req`，下一轮继续。
- 切块期间该请求还不能 decode，会推高它的 TTFT，但能避免大 prompt 阻塞其他请求。
- 当前 benchmark 的 ISL=512 < 2048，所以没有观察到 chunked prefill。

### 4.6 调度策略

- `--schedule-policy` 默认 `fcfs`（先来先服务）。
- `policy.calc_priority(waiting_queue, running_batch)` 在 `scheduler.py:3239` 调用；其他可选策略包括 `lpm`（最长前缀匹配）等。
- 当前 server 没开 priority scheduling，所以队列顺序就是请求到达顺序。

---

## 5. Decode 批次更新：`update_running_batch`

`scheduler.py:3487`：

1. `batch.filter_batch()`：移除已经结束的请求。
2. `batch.check_decode_mem()`：检查 KV 是否够跑下一步 decode。
3. 不够 → `batch.retract_decode()`：
   - 把部分请求 retract 回 waiting queue（`retraction_policy=length`）；
   - 记录 `num_retracted_reqs`、释放的 token 数、mamba slot 数；
   - 被 retract 的请求之后重新 prefill，TTFT 会显著变差。
4. 够 → `new_token_ratio_tracker.decay_step()`，正常 decode。

当前负载（ISL 512 / OSL 64，并发 ≤32）远低于 328K token 容量，没有触发 retraction。

---

## 6. 日志字段怎么读

每行 `Prefill batch` / `Decode batch` 的含义：

| 字段 | 含义 |
|---|---|
| `#new-seq` | 本批新加入的请求数 |
| `#new-token` | 本批 prefill 的新 token 数 |
| `#cached-token` | 命中前缀缓存的 token 数（当前 `disable-radix-cache`，恒为 0） |
| `full token usage` | KV token pool 使用率 |
| `mamba usage` | mamba state slot 使用率 |
| `#running-req` | prefill 行里是本批加入**之前**的 running 数；decode 行里是本步实际 bs |
| `#queue-req` | waiting queue 里的请求数 |
| `#pending-token` | 已在跑但还没被调度的 token 数（例如 chunked 未完成） |
| `cuda graph` | 本批是否走 CUDA graph（见文档 05） |
| `input throughput` | 本批 prefill token/s |
| `gen throughput` | 本批 decode token/s |

---

## 7. 实测案例：conc 16 / 64 请求 / ISL 512 / OSL 64

日志还原出的完整 wave 结构（4 个 wave）：

```
queue=11 ──prefill 1 seq (512 tok)──► running=1
         ──prefill 4 seq (2048 tok)──► running=5,  queue=7
         ──prefill 4 seq (2048 tok)──► running=9,  queue=3
         ──prefill 4 seq (2048 tok)──► running=13, queue=0
         ──prefill 3 seq (1536 tok)──► running=16
         ──decode × 64 步 (bs=16, graph=False)──► 全部完成
```

解释：

- 一个 wave 的 16 个请求不是同一瞬间进入 waiting queue 的，而是客户端信号量释放 slot 后陆续发出的；第一个请求先到，先被 prefill，后续请求在下一轮 scheduler 迭代中批量进来。
- prefill 攒满 4 个（2048 token）就发一批；`queue` 从 11 → 7 → 3 → 0 是准入消耗。
- 16 个请求全部进入 running 后，队列为空，scheduler 开始连续 decode。
- 由于 random-ids 数据集的 64 个请求 **输出长度完全相同（OSL=64）**，它们几乎同时结束，于是形成整齐的“wave”。真实业务里输出长度不一，prefill 和 decode 会持续交错，而不是这种整齐的 wave。
- 每个 wave 结束后释放 16 个 slot，客户端立即补 16 个新请求，进入下一个 wave。

---

## 8. 关键结论

1. Scheduler 每步的优先级是 **prefill 优先**，但 prefill 受 token/请求数/KV/mamba 四类预算约束。
2. `chunked_prefill_size=2048` 决定单批 prefill 的 token 上限；`max_prefill_tokens=16384` 是更高一层的总预算。
3. 请求数上限由 `max_running_requests`（184）与 mamba slot 共同决定；队列长度是“想跑但暂时没预算”的请求数。
4. 默认 overlap scheduler 让 CPU 准备下一批和 GPU 跑当前批重叠；连续 prefill 之间会关闭 overlap 以优化 TTFT。
5. 固定长度压测会出现“wave”式的调度行为；不要把这种整齐结构当成所有真实负载的普遍规律。
