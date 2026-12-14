# 05 · CUDA Graph max bs 与凑 batch

> 实验环境：Qwen3.5-0.8B，单卡 RTX 5070 12GB
> 服务端参数：`--cuda-graph-backend-decode full`
> 代码版本：`/home/sunkx/sglang`，commit e161bd126

本文回答：**`max cuda graph bs` 这个参数在组 batch 时到底怎么生效？padding 怎么发生？超过上限会怎样？**

---

## 1. 为什么需要 CUDA graph

- 单步 decode 的计算量很小，GPU kernel launch、Python/CPU 调度占比很高。
- CUDA graph 把一整步 decode 的所有 GPU 操作录制下来，之后一次 `graph.replay()` 提交，减少 launch 开销。
- 代价：每个 batch size 要单独 capture 一份，显存随 capture 的数量和大小增加。

SGLang 里分两种：

| 阶段 | backend | 说明 |
|---|---|---|
| decode | `full` | 整步 capture，一次 replay |
| prefill | `breakable` | 分段 capture，可被中断/拼接，适合变长 prefill |

当前 server 的参数：

```
cuda_graph_backend_decode = 'full'
cuda_graph_config.decode  = max_bs=8,  bs=[1, 2, 4, 8]
cuda_graph_config.prefill = max_bs=2048, bs=[4, 8, 12, ..., 2048]
```

---

## 2. capture 列表是怎么生成的

### 2.1 代码

`server_args.py:5083 _generate_decode_cuda_graph_batch_sizes(max_bs)`：

```python
if disable_cuda_graph_padding:
    capture_bs = list(range(1, max_bs + 1))
elif speculative_algorithm is None:
    capture_bs = (
        [1, 2, 4, 8, 12]
        + list(range(16, 257, 8))
        + list(range(272, 512, 16))
        + list(range(512, max_bs + 1, 32))
    )
capture_bs = [bs for bs in capture_bs if bs <= max_bs]
if max_bs not in capture_bs:
    capture_bs.append(max_bs)
```

- `max_bs=8` → `[1, 2, 4, 8]`
- `max_bs=16` → `[1, 2, 4, 8, 12, 16]`
- `max_bs=32` → `[1, 2, 4, 8, 12, 16, 24, 32]`

### 2.2 默认 max_bs 怎么来的

`--cuda-graph-max-bs-decode` 不指定时，SGLang 按显存容量给一个默认值（`server_args.py:4755` 附近的内存启发式）：

- 12GB 卡 + `chunked_prefill_size=2k` 档位 → decode `max_bs=8`。
- 更大显存会给 24 / 32 / 80 等。

所以本次实验的默认配置下，decode 只 capture 了 bs ≤ 8。

### 2.3 显存代价

实测：

| max_bs | capture 列表 | decode graph 显存 | capture 后剩余 |
|---:|---|---:|---:|
| 8 | [1,2,4,8] | 0.10 GB | 1.42 GB |
| 16 | [1,2,4,8,12,16] | 0.12 GB | 1.30 GB |

对小模型来说，多 capture 到 16 的代价很小。

---

## 3. 凑 batch 时怎么决定用不用 graph

### 3.1 `can_run_graph`

`decode_cuda_graph_runner.py:583 can_run_graph`：

```python
cuda_graph_bs = forward_batch.batch_size          # 本步实际 bs

if disable_padding:
    is_bs_supported = backend.can_run(forward_batch, graph_key)  # 必须精确命中
else:
    is_bs_supported = cuda_graph_bs <= self.max_bs               # 只要不超过上限
```

- 默认允许 padding：**实际 bs ≤ max_bs 就可以走 graph**。
- `--disable-cuda-graph-padding`：必须存在精确匹配的 captured shape，否则 eager。

### 3.2 padding：`_pad_to_bucket`

`base_cuda_graph_runner.py:137`：

```python
index = bisect.bisect_left(buckets, raw_size)   # 最小的 bucket >= raw_size
return buckets[index]
```

`decode_cuda_graph_runner.py:1219-1238`：

```python
raw_bs = forward_batch.batch_size
bs = self._pad_to_bucket(raw_bs, self.capture_bs)
padded_num_tokens = bs * self.captured_req_width
buffer_registry.fill_from(
    forward_batch,
    raw_bs=raw_bs,
    padded_bs=bs,
    raw_num_tokens=raw_num_token,
    padded_num_tokens=padded_num_tokens,
)
```

含义：

- 实际 7 个请求、capture 列表是 `[1,2,4,8]` → 用 **bs=8 的 graph**，多出来的 1 个 slot 用 dummy 数据填充。
- 实际 13 个请求、max_bs=16 → 用 **bs=16 的 graph**，padding 3 个。
- 实际 9 个请求、max_bs=16 → 用 **bs=12 的 graph**（12 是 ≥9 的最小 bucket）。

### 3.3 padding 表

假设 `max_bs=16`，capture 列表 `[1,2,4,8,12,16]`：

| 实际 bs | 使用的 graph bs | 浪费 slot |
|---:|---:|---:|
| 1 | 1 | 0 |
| 2 | 2 | 0 |
| 3 | 4 | 1 |
| 5 | 8 | 3 |
| 7 | 8 | 1 |
| 9 | 12 | 3 |
| 13 | 16 | 3 |
| 16 | 16 | 0 |

`max_bs=8` 时，bs=9~16 没有可用的 bucket，直接 eager。

### 3.4 replay

`full_cuda_graph_backend.py:144`：

```python
def replay(self, shape_key, static_forward_batch, **kwargs):
    self._graphs[shape_key].replay()
    return self._outputs[shape_key]
```

- torch profiler trace 里，decode 的所有 kernel 都归到
  `full_cuda_graph_backend.py:144 replay` / `cudaGraphLaunch`，说明走了 graph。
- eager 模式下则是逐个 kernel launch，CPU API 调用次数明显增多。

---

## 4. A/B 实测

固定 ISL 512 / OSL 64，对比三种 decode graph 配置：

| workload | 配置 | 实际 bs | graph | 输出吞吐 (tok/s) | TPOT mean (ms) | duration (s) |
|---|---|---:|---|---:|---:|---:|
| conc 8 | `max_bs=8`（默认） | 8 | True | **1519.8** | **4.13** | 1.35 |
| conc 8 | `--cuda-graph-backend-decode disabled` | 8 | False | 694.3 | 9.49 | 2.95 |
| conc 16 | `max_bs=8` | 16 | False | 1253.9 | 10.94 | 3.27 |
| conc 16 | `--cuda-graph-max-bs-decode 16` | 16 | True | **2213.6** | **5.33** | 1.85 |
| conc 16 | `--cuda-graph-backend-decode disabled` | 16 | False | 1326.9 | 10.25 | 3.09 |

### 4.1 结论

1. **同 bs=8：graph on vs off**
   - 吞吐 1519.8 vs 694.3 tok/s（2.2 倍）
   - TPOT 4.13 vs 9.49 ms（2.3 倍）
2. **同 bs=16：capture 到 16 vs 默认 max_bs=8**
   - 吞吐 2213.6 vs 1253.9 tok/s（+76%）
   - TPOT 5.33 vs 10.94 ms（−51%）
3. **默认 max_bs=8 是并发 9~16 吞吐回落的直接原因**。
4. 并发 32 时 bs=32 仍是 eager；如果继续把 max_bs 提到 32，理论上还能再拿一截，但要看显存是否够（当前每加一档 graph 显存只增加约 0.02GB，可以尝试）。
5. 完全关闭 graph（eager）在 bs=16 时并不比“默认 max_bs=8 的 eager bs16”快多少（1326.9 vs 1253.9），说明差距主要来自解码 graph，不是 prefill graph。

### 4.2 `--disable-cuda-graph` 的坑

`server.sh` 里显式写了：

```bash
--cuda-graph-backend-decode full
```

这时再加 `--disable-cuda-graph` **不会生效**：`disable_cuda_graph=True` 会被显式 backend 覆盖，服务端仍然 capture。要真正关闭必须：

```bash
--cuda-graph-backend-decode disabled
# 或
--cuda-graph-config '{"decode":{"backend":"disabled"}}'
```

---

## 5. Prefill 的 CUDA graph

- prefill 用 `breakable` backend，capture 列表是 token 数（4, 8, 12, ..., 2048）。
- 当前日志里 prefill batch 的 token 数 512 / 1536 / 2048 都在列表里，所以 `cuda graph: True`。
- 1 token 的 prefill（健康检查那种）不在列表里 → `cuda graph: False`。
- prefill graph 主要影响大 batch prefill 的 launch 开销；本次 thread 里它不是主要瓶颈。

---

## 6. 怎么选 max_bs

### 6.1 原则

- **max_bs ≥ 你的 decode 并发峰值**，否则峰值时掉出 graph。
- 但 max_bs 越大，capture 越多、graph 显存越高，且 padding 粒度越粗（例如 bs=9~12 都按 12 跑）。
- 先看客户端/服务端并发上限，再设置略高于它的值。

### 6.2 建议

```bash
# 并发预计 ≤8：默认即可
bash server.sh

# 并发预计 9~16
bash server.sh --cuda-graph-max-bs-decode 16

# 并发预计 17~32
bash server.sh --cuda-graph-max-bs-decode 32
```

启动后确认：

```bash
grep "Capture target decode CUDA graph begin" logs/server/server.log
# 看 bs=[...] 和 avail mem
```

如果 capture 时显存不够，会报错/回退，需要降低 max_bs 或提高 `--mem-fraction-static`。

### 6.3 和显存的权衡

- 增大 max_bs 会占更多 graph 显存，KV/mamba 池相应变小。
- 当前 12GB 卡、小模型下从 8 提到 16 只多 0.02GB，非常划算。
- 大模型/大 batch 时 graph 显存会显著增加，需要实测。

---

## 7. Profiling 证据

- torch trace：`logs/profile/torch/1797169660.6211174-TP-0.trace.json.gz`
  - decode kernel 全部来自 `full_cuda_graph_backend.py:144 replay`。
  - prefill kernel 来自 `breakable_cuda_graph.py replay`。
  - decode 的 GEMM 占比约 82%，GDN/Mamba 约 6~8%。
- nsys：`logs/profile/nsys/graph_on_bs16.nsys-rep`
  - 用 `nsys-ui` 打开可看 graph replay 的时间线和显存曲线。
  - `nsys stats` 的 kernel/内存汇总包含启动阶段，不代表纯 benchmark 窗口。

---

## 8. 结论

1. `max cuda graph bs` 是 decode CUDA graph 的 capture 上限；不是 batch 的硬上限，但超过它就会回退 eager。
2. 可以用 padding 覆盖任意 ≤ max_bs 的实际 bs：`bisect_left` 找最小的 ≥ 实际 bs 的 captured bucket。
3. 默认 12GB 卡上 max_bs=8，导致并发 9~16 掉出 graph；这是本次 sweep 里最明显的性能拐点。
4. 把 max_bs 提到 16，conc16 吞吐 +76%，TPOT −51%，显存代价只有约 0.02GB。
5. 要真正关闭 graph，必须用 `--cuda-graph-backend-decode disabled`，`--disable-cuda-graph` 会被显式 backend 覆盖。
