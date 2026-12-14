# 04 · Benchmark 指标是怎么算的

> 代码：`python/sglang/benchmark/serving.py`
> 后端：`--backend sglang`（原生 `/generate` 流式接口）
> 代码版本：`/home/sunkx/sglang`，commit e161bd126

本文逐条解释 `Serving Benchmark Result` 里每个数字的来源、公式、代码位置和常见误读。

---

## 1. 请求生命周期与计时点

`--backend sglang` 映射到 `async_request_sglang_generate`（`serving.py:657`）。单个请求的关键时间点：

```
st = perf_counter()                       # 发 POST 之前
  │ 网络 + tokenize + 排队 + prefill + 首个 decode
  ▼
第一个带 text 的流式 chunk 到达
  ttft = now - st
  │ 后续每个 chunk
  ▼
num_new_tokens = completion_tokens - last_completion_tokens
chunk_gap      = now - last_chunk_time
itl += [chunk_gap / num_new_tokens] * num_new_tokens
  │
  ▼
最后一个 chunk（含 [DONE]）
  latency = now - st
```

关键细节：

- `start_time = st`，用于后面按秒分桶统计并发和 token 速率。
- **TTFT 包含排队等待**；它不是“服务端 prefill 耗时”。
- 一个 chunk 如果携带多个 token（stream interval > 1、token 合并等），ITL 用 `gap / num_new_tokens` 均摊。
- `output_len` 取自服务端 `meta_info.completion_tokens`，不是客户端数 chunk。
- `latency` 在每个 chunk 时刷新，最终值是最后一个 chunk（通常是 `[DONE]`）的时间。

### 1.1 非流式后端

`--disable-stream` 或 OpenAI 非流式路径没有逐 token chunk：

- `ttft` 可能为 0，TTFT 统计不可用；
- ITL 为空，只统计 E2E；
- 具体行为见 `async_request_openai_completions` / `async_request_openai_chat_completions`。

---

## 2. 一次 benchmark 的流程

`benchmark()`（`serving.py:1337` 起）：

1. 构建 `input_requests`（每行是 `DatasetRow`）。
2. **warmup**：取第一个请求，`output_len = min(OSL, 32)`，跑 `warmup_requests`（默认 1）次。
3. warmup 失败则直接抛错；成功则打印 `Warmup completed ...`。
4. 可选 flush cache（环境变量/参数控制），当前未启用。
5. `time.sleep(1.0)`。
6. `benchmark_start_time = perf_counter()`，创建所有请求任务。
7. `asyncio.gather` 等全部完成。
8. `benchmark_duration = perf_counter() - benchmark_start_time`。
9. `calculate_metrics(...)` 汇总并打印。

所以：

- **warmup 请求不计入任何指标**。
- warmup 后的 1 秒 sleep 也不计入 duration。
- duration 从“创建任务前”到“全部 gather 完成”，包含客户端提交请求和网络时间。

---

## 3. 汇总指标公式

定义：

- `D` = `benchmark_duration`（秒）
- `completed` = 成功请求数
- `in_i` = 第 i 个请求的**计划**输入长度（`DatasetRow.prompt_len`）
- `out_i` = 第 i 个请求服务端报告的生成 token 数
- `T_i` = E2E latency
- `F_i` = TTFT
- `ITL_i` = 该请求所有 token 间隔的列表

### 3.1 吞吐类

| 指标 | 公式 | 代码 |
|---|---|---|
| Request throughput (req/s) | `completed / D` | `serving.py:1235` |
| Input token throughput (tok/s) | `Σ in_i / D` | `serving.py:1236` |
| Output token throughput (tok/s) | `Σ out_i / D` | `serving.py:1237` |
| Total token throughput (tok/s) | `(Σ in_i + Σ out_i) / D` | `serving.py:1239` |

注意：

- `in_i` 用的是**数据集计划长度**，不是服务端 usage。
- 只有 `--tokenize-prompt` 时，计划长度才和服务端实际 prefill token 完全一致；否则 `random-ids` 会 decode→encode 漂移。
- 失败请求计 0，不进入 `Σ out_i`；`completed` 只数成功请求。

### 3.2 延迟类

| 指标 | 公式 | 说明 |
|---|---|---|
| E2E latency | `T_i` | 最后一个流式 chunk 的时间 |
| TTFT | `F_i` | 第一个带 text 的 chunk 时间 |
| TPOT | `(T_i - F_i) / (out_i - 1)` | 仅 `out_i > 1`；先每请求算，再跨请求统计 |
| ITL | 所有请求的所有 `ITL_i` 合并 | 不是先对每请求求平均；长输出请求权重更大 |
| Max ITL | `max(所有 ITL)` | 反映卡顿/调度停顿 |

统计量：

- mean/median/std 用 numpy。
- P90/P95/P99 用 `np.percentile`，默认**线性插值**。
- TPOT 只对 `out_i > 1` 的请求计算；单 token 请求不影响 TPOT。
- ITL 列表长度 = `Σ(out_i - 1)`，所以长请求对百分位影响更大。

### 3.3 并发类

| 指标 | 公式/算法 | 代码 |
|---|---|---|
| Concurrency | `Σ T_i / D` | `serving.py:1268` |
| Max request concurrency | 客户端 `--max-concurrency` 的值 | 打印用 |
| Peak concurrent requests | 1 秒分桶最大重叠请求数 | `serving.py:1173-1204` |
| Peak output token throughput | 1 秒分桶最大完成 token 数 | `serving.py:1187-1203` |

`Peak concurrent requests` 的算法：

1. 取所有成功请求的 `min(start_time)` 和 `max(start+latency)`。
2. `duration_seconds = ceil(max_end - min_start) + 1`，开一个按秒的数组。
3. 对每个请求，把它覆盖的 `[start, end]` 落到的秒桶各 +1。
4. 取数组最大值。

这是**粗粒度**统计：

- 一个请求即使只在某一秒里存在了几毫秒，也会把这一秒整桶 +1。
- 请求区间会跨桶交叉叠加，所以“峰值”可能远大于客户端并发上限。

实测例子：客户端并发 4、16 个请求，`Peak concurrent requests = 16`，而实际同时在飞的请求从未超过 4。

`Peak output token throughput` 同理：

- 每个 token 的完成时刻 = `start + ttft + 累计 ITL`；
- 落到整秒桶里累加；
- 取最大桶值。也是粗粒度指标。

---

## 4. `retokenized` 指标

```
Total generated tokens (retokenized)
  = Σ len(tokenizer.encode(generated_text, add_special_tokens=False))
```

- 真实生成 token 是 `Σ out_i`（服务端 completion_tokens）。
- 把生成文本 decode 回字符串，再 encode，token 数可能不同（BPE 边界歧义、特殊 token 等）。
- 例：conc 4 / 16 请求 / OSL 64，真实 1024，retokenized 1019。
- 这个指标主要用于某些后端/投机解码的 ITL 校正；**判断生成长度看 `Total generated tokens`**。

当 `accept_length > 0` 且 backend 是 `sglang-oai*` 时，ITL 会用 retokenized 口径；原生 `sglang` 用真实 ITL。

---

## 5. 实测校验（conc 4 / 16 请求 / ISL 512 / OSL 64）

| 指标 | 实测值 | 手工核算 |
|---|---|---|
| Total input tokens | 8192 | 16 × 512 = 8192 ✓ |
| Total generated tokens | 1024 | 16 × 64 = 1024 ✓ |
| Total generated (retokenized) | 1019 | decode→encode 差异 |
| Benchmark duration | 1.12 s | 16 / 14.35 ≈ 1.115 s ✓ |
| Input throughput | 7346.85 | 8192 / 1.115 ≈ 7346 ✓ |
| Output throughput | 918.36 | 1024 / 1.115 ≈ 918 ✓ |
| Concurrency | 3.97 | 客户端信号量 4，平均在途 3.97 ✓ |
| Peak concurrent requests | 16 | **1s 分桶伪峰值**，并发上限只有 4 |
| Max ITL | 25.11 ms | 均值 3.65ms，尖峰来自 prefill 插入/调度 |

---

## 6. 常见误读清单

1. **`Max request concurrency` 是客户端信号量**，不是服务端实测并发。
2. **`Peak concurrent requests` 是 1 秒分桶粗估**，可能远大于真实并发；真实并发看服务端 `#running-req`。
3. **`Concurrency` 是时间平均**（ΣE2E / D），不是峰值。
4. **`Input token throughput` 用计划长度**；只有 `--tokenize-prompt` 时准确。
5. **TTFT 包含排队**；它不是 prefill 计算时间。
6. **ITL 是 token 级合并统计**；TPOT 是请求级平均。
7. **`Total generated tokens (retokenized)` 不是真实生成长度**。
8. **warmup 不计入指标**，但会占 GPU、影响首请求状态。
9. **`--random-range-ratio 0`（默认）时长度是 `[1, 设定值]` 均匀随机**，不是固定值；要精确控制必须 `--random-range-ratio 1.0`。
10. **`request_rate=inf`** 时所有请求瞬间发出；要模拟真实到达率用 `--request-rate`。

---

## 7. 怎么复现与核对

```bash
# 精确长度
bash bench.sh 4 16 512 64

# 看完整参数
cat logs/bench/bs4_isl512_osl64.txt | head -5
```

建议每次记录：

- `Successful requests`
- `Benchmark duration`
- `Total input/generated tokens`
- `Output token throughput`
- `Mean/P95 TTFT`
- `Mean/P95 TPOT`
- `P95/Max ITL`
- `Concurrency`

对比不同配置时，至少固定 ISL/OSL/请求数/并发，并注意 CUDA graph 的 max bs 是否跨过了行为拐点（文档 05）。
