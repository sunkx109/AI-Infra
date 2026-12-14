# 06 · 最大并发与 CUDA Graph max bs 是两回事

> 实验环境：Qwen3.5-0.8B，单卡 RTX 5070 12GB
> 服务端参数：`--context-length 32768 --mem-fraction-static 0.80 --disable-radix-cache --cuda-graph-backend-decode full`
> 代码版本：`/home/sunkx/sglang`，commit e161bd126

本文回答：**起 server 时 “最大并发” 和 `--cuda-graph-max-bs-*` 分别管什么？两者怎么配合？调错了会怎样？**

---

## 1. 一句话结论

| 参数 | 管什么 | 超了会怎样 |
|---|---|---|
| `--max-running-requests` | 调度器**允许同时运行多少条请求**（running batch 上限） | 超出的请求进入 waiting queue，等 slot 空出来，**不会报错** |
| `--cuda-graph-max-bs-decode`（旧别名 `--cuda-graph-max-bs`） | decode 阶段 **CUDA Graph 预先 capture 的最大 batch size**（请求数） | 超出的 decode batch **回退 eager 执行**，结果正确但变慢 |
| `--cuda-graph-max-bs-prefill` | prefill 阶段 CUDA Graph 的 capture 上限（单位是 **token 数**，不是请求数） | 超出的 prefill batch 回退 eager |

记忆方式：

- `max-running-requests` 是**准入上限**——决定“能不能同时跑这么多请求”；
- `cuda-graph-max-bs` 是**加速上限**——决定“这么大的 batch 能不能走 graph 快路径”。

**两者没有强绑定**：scheduler 不会因为 graph 上限小而拒绝请求，也不会因为并发上限大而自动扩大 graph capture。

---

## 2. `--max-running-requests` 详解

### 2.1 作用点

- 定义：`server_args.py:779`
- 调度准入：scheduler / SchedulePolicy 检查 running 请求数，`scheduler.py:1029-1056`、`schedule_policy.py:517-609`
- 相关运行期结构也按它分配，例如 `scheduler.py:1386` 的 `buffer_size = max_running_requests * 2`

### 2.2 默认值怎么来

`server_args.py` 里默认是 `None`，启动时由 `kv_cache_configurator.py:1882 resolve_max_num_reqs` 计算，大致是：

```text
默认:
  estimated = clamp(int(token_capacity / context_len * 512), 2048, 4096)
  max_running = min(estimated, token_capacity // 2)

显式指定 --max-running-requests N:
  max_running = min(N // attn_dp_size, token_capacity // 2)
```

如果是 hybrid/Mamba 模型，还会再叠加一层 mamba state cache 限制：

```text
max_running = min(max_running, max_mamba_cache_size / mamba_ratio)
```

本机实测（Qwen3.5-0.8B / 12GB）：

| 项 | 数值 |
|---|---:|
| `max_total_num_tokens` | 328,261（约 328k） |
| KV 可支撑并发（ISL+OSL=576） | ~570 |
| `max_mamba_cache_size` | 183（另一轮为 184） |
| **最终 `max_running_requests`** | **183** |

启动日志会明确打印：

```text
max_running_requests is capped to 183 by the mamba state cache
max_total_num_tokens=328261, ..., max_running_requests=183
```

也就是说，**本机真正卡并发的是 mamba state cache，不是 KV，也不是 cuda graph**（详见文档 02）。

### 2.3 常见误区

- 没有 `--max-running-batch-size` 这个 flag，正确的名字是 `--max-running-requests`。
- `bench.sh --max-concurrency` 是**客户端信号量**；服务端并发上限仍是 `max_running_requests`。客户端开 200 时，多出的请求在服务端 waiting queue 排队。

---

## 3. `--cuda-graph-max-bs-*` 详解

### 3.1 作用点

- flag 定义：`server_args.py:1852`（`cuda_graph_max_bs_decode`）、`server_args.py:1857`（`cuda_graph_max_bs_prefill`）
- 旧别名 `--cuda-graph-max-bs` → `--cuda-graph-max-bs-decode`（`server_args.py:8670-8675`）
- 也支持 JSON：`--cuda-graph-config '{"decode":{"backend":"full","max_bs":16}}'`

它影响两件事：

1. **capture 列表**：`server_args.py:5083 _generate_decode_cuda_graph_batch_sizes(max_bs)` 生成要 capture 的 batch size 集合；
2. **静态 buffer**：decode graph 的静态缓冲区按 `max_bs` 分配（`decode_cuda_graph_runner.py:322-324`）。

decode 的 capture 列表（非 speculative、非 disable padding）：

```python
[1, 2, 4, 8, 12] + range(16, 257, 8) + range(272, 512, 16) + range(512, max_bs + 1, 32)
```

不足 `max_bs` 时最后会补上 `max_bs`：

- `max_bs=8` → `[1, 2, 4, 8]`
- `max_bs=16` → `[1, 2, 4, 8, 12, 16]`
- `max_bs=32` → `[1, 2, 4, 8, 12, 16, 24, 28, 32]`

### 3.2 默认值怎么来

不指定时按 GPU 显存给默认值（`server_args.py:4778-4845`，`tp_size < 4` 时）：

| GPU 显存 | 默认 decode `max_bs` |
|---|---:|
| < 20 GB（T4/4080/5070 等） | 8 |
| < 35 GB（A10/4090/5090） | 24 |
| < 60 GB（A100 40G/L40） | 32 |
| < 90 GB（H100/A100 80G） | 256 |
| < 160 GB（H20/H200） | 256 |
| ≥ 160 GB（B200/MI300） | 512 |
| 取不到显存 | 160 |

本机 RTX 5070 12GB 落在第一档，所以默认是 **8**；本次实验通过 `--cuda-graph-max-bs-decode 16` 提到了 16。

### 3.3 超过 max_bs 会怎样

`decode_cuda_graph_runner.py:583 can_run_graph`：

```python
cuda_graph_bs = forward_batch.batch_size
if self.disable_padding:
    is_bs_supported = self.backend.can_run(forward_batch, graph_key)  # 必须精确命中
else:
    is_bs_supported = cuda_graph_bs <= self.max_bs
```

- 默认允许 padding：只要实际 `bs <= max_bs`，就用 `bisect_left` 找最小的 ≥ 实际 bs 的 captured bucket，多出的 slot 用 dummy 填（详见文档 05）。
- `bs > max_bs`：`can_run_graph` 返回 False，**回退 eager**。请求照常执行、输出正确，但 kernel launch 开销回来，decode 明显变慢。
- `--disable-cuda-graph-padding` 时更严格：即使 `bs <= max_bs`，也必须精确等于某个 captured bucket，否则也走 eager。

---

## 4. 两者交叉组合的效果

| `max_running_requests` | `cuda_graph_max_bs_decode` | 实际行为 |
|---|---|---|
| 大 | 小（默认 8） | 服务端能同时跑很多请求；但 decode batch > 8 时掉出 graph → eager，高并发时性能反而可能比低并发差 |
| 小（如 8） | 大（如 256） | 请求不会超过 8 个并发；多 capture 的 graph 和静态 buffer 白占显存、拖慢启动 |
| 匹配（并发峰值 ≤ max_bs） | 匹配 | 最优：请求都能准入，decode 全程走 graph |
| 并发 > max_bs 且显存不够 | 无法再调大 | 高并发段只能接受 eager，或者降低客户端并发 / 用更小模型 / 更多 TP |

显存上的间接耦合：

1. **graph 显存随 max_bs 增长**：实测 12GB 卡上 `max_bs` 8 → 16，decode graph 显存 0.10 GB → 0.12 GB；
2. **默认 `mem_fraction_static` 估算包含 max_bs**：`server_args.py:4760-4771` 用
   `reserved_mem = chunked_prefill_size * 1.5 + max_bs * 2`（GB）估算激活 + graph 预留，max_bs 越大，默认留给静态池（KV/mamba）的比例越小；
3. **graph 显存和 KV/mamba 池争夺同一块卡**：如果 mamba state cache 是并发瓶颈（本机就是），把 `max_bs` 调得很大可能挤占 mamba 池，反而降低 `max_running_requests`。

---

## 5. 本次实验中的实际表现

固定 ISL 512 / OSL 64，服务端默认 `max_running_requests=183`，decode graph 默认 `max_bs=8`：

| 并发 | 默认 max_bs=8 | 改 max_bs=16 | 说明 |
|---:|---|---|---|
| 8 | 1519.8 tok/s，TPOT 4.13 ms（graph） | — | 未超上限 |
| 16 | 1253.9 tok/s，TPOT 10.94 ms（**eager**） | **2213.6 tok/s，TPOT 5.33 ms（graph）** | 默认掉出 graph，改 16 后 +76% |
| 32 | 1999.9 tok/s，TPOT 12.78 ms（eager） | — | 32 仍 > 16，继续 eager；再提 max_bs=32 可能继续受益 |

关键点：**并发 16 时服务端远没到 183 的准入上限**，请求全都在跑；性能跌落纯粹是 CUDA graph 上限只有 8 导致的 eager 回退。

---

## 6. 启动时怎么确认这两个值

```bash
# 看 server_args / 启动日志
grep -E "max_running_requests is capped|max_total_num_tokens=.*max_running_requests" logs/server/server.log

# 看 decode/prefill graph capture
grep "Capture target decode CUDA graph begin" logs/server/server.log
# 例: backend=full, num_tokens_per_req=1, bs=[1, 2, 4, 8, 12, 16], avail mem=1.40 GB
```

`server.log` 第 6 行的完整 `server_args=...` 里也能直接看到：

```text
max_running_requests=None,
cuda_graph_config=CudaGraphConfig(
  decode=PhaseConfig(backend='full', max_bs=16, bs=[1,2,4,8,12,16], ...),
  prefill=PhaseConfig(backend='breakable', max_bs=2048, ...)
)
```

跑 benchmark 时用调度日志验证：

```bash
grep "Decode batch" logs/server/server.log | tail
# 看 #running-req 是否接近 max_running_requests，以及 cuda graph: True/False
```

`cuda graph: False` 且 batch 较大，通常就是超了 `max_bs`。

---

## 7. 调参建议

1. **先定并发上限**：按业务期望和显存定 `--max-running-requests`。Qwen3.5 hybrid 模型若被 mamba state cache 卡住，单纯调大它无效，需要配合 `--max-mamba-cache-size`、`--mamba-full-memory-ratio` 或 `--mamba-ssm-dtype bfloat16`（见文档 02）。
2. **再让 graph max_bs 覆盖并发峰值**：
   ```bash
   # 并发预计 ≤8（本机默认）
   bash server.sh
   # 并发预计 9~16
   bash server.sh --cuda-graph-max-bs-decode 16
   # 并发预计 17~32
   bash server.sh --cuda-graph-max-bs-decode 32
   ```
   原则是 `cuda_graph_max_bs_decode >= 预期峰值并发`，否则峰值阶段回退 eager。
3. **不要设远大于并发**：capture 变多、显存和启动时间增加，padding 粒度也会变粗（bs=9~12 都按 12 跑）；可能反过来挤压 KV/mamba，降低真正能并发的请求数。
4. **prefill graph** 默认是 breakable，`max_bs` 是 token 数（本机 2048 = `chunked_prefill_size`）；除非 prefill 是瓶颈且确认 shape 不命中，一般不需要调 `--cuda-graph-max-bs-prefill`。

---

## 8. 结论

1. `--max-running-requests` 是**调度器 running batch 的硬准入上限**，默认由 KV 容量估算，hybrid 模型还会被 mamba state cache 压得更低（本机 183）。
2. `--cuda-graph-max-bs-decode` 是**decode CUDA graph 的 capture 上限**，超了不拒绝请求，只回退 eager 变慢；默认按显存分档，12GB 卡默认是 8。
3. 两者没有直接联动：调度器不会因为 graph 上限小而不放行请求，也不会因为并发上限大而自动扩大 capture。
4. 调参顺序：先确定实际并发（mamba/KV 决定），再把 decode graph max_bs 设到不低于并发峰值；同时注意 graph 显存和 mamba/KV 池的竞争。
