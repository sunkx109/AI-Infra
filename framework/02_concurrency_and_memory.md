# 02 · 最大并发与显存限制

> 实验环境：Qwen3.5-0.8B，单卡 RTX 5070 12GB
> 服务端参数：`--context-length 32768 --mem-fraction-static 0.80 --disable-radix-cache --cuda-graph-backend-decode full`
> 代码版本：`/home/sunkx/sglang`，commit e161bd126

本文回答：**“最大并发”到底由什么决定？显存是怎么把并发卡住的？**

---

## 1. 启动时的显存账本

启动日志（`logs/server/server.log`）给出的关键数字：

| 项 | 数值 |
|---|---:|
| GPU 总显存 | 12,227 MiB ≈ 11.94 GiB |
| `mem_fraction_static` | 0.80 |
| 权重 | 1.72 GB |
| 权重加载后可用 | 9.48 GB |
| mamba conv_state | 0.11 GB |
| mamba ssm_state | 3.25 GB |
| KV cache（K + V） | 3.76 GB |
| CUDA graph | 0.54 GB（prefill 0.44 + decode 0.10） |
| memory pool 结束剩余 | 2.31 GB |
| `max_total_num_tokens` | 328,587 |
| `max_running_requests` | 184 |

显存分区大致是：

```
┌──────────────────────── 12GB ────────────────────────┐
│ 权重 1.72 │ mamba 3.36 │ KV 3.76 │ graph 0.54 │ 预留/激活 2.31 │
└──────────────────────────────────────────────────────┘
                └──────── mem_fraction_static=0.8 控制 ────────┘
```

- `--mem-fraction-static` 决定静态池（权重 + KV + mamba + graph）能占多少显存。
- 剩余部分留给临时激活、通信 buffer、CUDA context 等。

---

## 2. KV cache 的大小是怎么算的

### 2.1 模型结构

`/home/sunkx/models/Qwen3.5-0.8B/config.json`：

- 24 层，其中 **6 层 full attention**（`layer_types` 里每隔 4 层一个 `full_attention`）。
- 18 层 `linear_attention`（GDN/Mamba，不占 KV cache）。
- `num_key_value_heads = 2`，`head_dim = 256`，dtype `bfloat16`（2 bytes）。

### 2.2 每 token 的 KV 字节数

```
每 token KV = full_attn_layers × 2(K,V) × kv_heads × head_dim × dtype_bytes
            = 6 × 2 × 2 × 256 × 2
            = 12,288 bytes/token
            ≈ 12 KiB/token
```

### 2.3 与实测对照

```
328,587 tokens × 12,288 B = 4,037,678,   B ≈ 3.76 GiB
```

和服务端日志的 `K 1.88 GB + V 1.88 GB = 3.76 GB` 完全吻合。

### 2.4 输入和输出都占 KV

- 一个请求的总 KV = `(ISL + OSL) × 12 KiB`。
- 例如 ISL 512 / OSL 64：`576 × 12 KiB ≈ 6.75 MiB`。
- 328,587 token 的池子理论上能放 **约 570 个**这样的请求。

---

## 3. Mamba state cache 才是当前瓶颈

Qwen3.5 是 hybrid GDN 模型，除了 KV，还要为每个请求维护 GDN 的 recurrent state。

### 3.1 state 大小

- 18 个 linear attention 层。
- 每层 `linear_num_value_heads = 16`，key/value head dim = 128。
- ssm state 按 fp32 估算：

```
每请求 ssm state ≈ 18 × 16 × 128 × 128 × 4 B
                 = 18,874,368 B
                 ≈ 18 MiB
```

- conv state 每请求约 0.6 MiB。

### 3.2 与实测对照

```
184 个 slot × 18 MiB ≈ 3.31 GiB  （日志 ssm_state 3.25 GB）
184 个 slot × 0.6 MiB ≈ 0.11 GiB （日志 conv_state 0.11 GB）
```

所以启动日志才会打印：

```
max_running_requests is capped to 184 by the mamba state cache
(max_mamba_cache_size=184, 1 state slots per request)
```

**184 不是 KV 容量算出来的，而是 mamba state slot 的数量上限。**

---

## 4. 并发上限的完整公式

服务端实际可并发的请求数：

```
max_running = min(
    CLI --max-running-requests（若显式设置）,
    mamba_state_slots = max_mamba_cache_size,          # 当前 184
    KV_token_capacity / (ISL + OSL),                   # 328587 / 576 ≈ 570
    ...
)
```

当前 workload：

- ISL 512 + OSL 64 = 576 token/请求 → KV 可支撑 ~570 并发。
- mamba slots = 184。
- 所以 **184 是瓶颈**。

什么时候变成 KV 瓶颈？

```
328,587 / 184 ≈ 1,786 token/请求
```

即 **ISL + OSL 超过 ~1786** 时，KV 容量会先于 184 成为限制。

### 4.1 客户端并发 ≠ 服务端并发

- `bench.sh` 的 `--max-concurrency` 是**客户端信号量**，只限制同时在飞的请求数。
- 服务端真正的上限是 `max_running_requests`（184），由 scheduler 的 `get_num_allocatable_reqs` 检查。
- 客户端并发 16 时，服务端跑 16 个；客户端并发开到 200 时，服务端最多 184 个在跑，其余在 waiting queue。

---

## 5. 并发 sweep 实测

固定 ISL 512 / OSL 64，服务端默认 decode graph `max_bs=8`：

| 并发 | 请求数 | 输出吞吐 (tok/s) | 总吞吐 (tok/s) | 平均在途 | TTFT mean (ms) | TTFT p95 (ms) | TPOT mean (ms) | ITL p95 (ms) | Max ITL (ms) |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 32 | 306.8 | 2761.3 | 1.00 | 17.1 | 17.6 | 3.03 | 3.13 | 3.5 |
| 2 | 32 | 527.8 | 4750.4 | 1.99 | 26.6 | 28.2 | 3.42 | 3.55 | 6.5 |
| 4 | 32 | 930.0 | 8370.3 | 3.98 | 46.1 | 49.5 | 3.61 | 3.72 | 25.3 |
| 8 | 32 | 1519.8 | 13677.9 | 7.95 | 74.4 | 91.8 | 4.13 | 4.01 | 68.4 |
| 16 | 64 | 1253.9 | 11285.5 | 15.95 | 124.9 | 194.6 | 10.94 | 10.80 | 171.0 |
| 32 | 128 | 1999.9 | 17999.1 | 31.89 | 215.4 | 364.6 | 12.78 | 10.99 | 346.5 |

### 5.1 怎么读这张表

- **并发 1~8：线性扩展**，吞吐从 306.8 涨到 1519.8 tok/s，TPOT 只从 3.03 涨到 4.13ms。
- **并发 8 → 16：吞吐反而下降**（1519.8 → 1253.9），TPOT 从 4.13 跳到 10.94ms。
  这不是显存或 mamba 上限（16 远小于 184），而是 **CUDA graph 的 max_bs=8**：bs=16 掉出 captured graph，回退 eager（详见文档 05）。
- **并发 16 → 32：吞吐回升**到 1999.9 tok/s。bs=32 仍是 eager，但更大 batch 摊薄了每 token 成本。
- **TTFT 随并发近似线性增长**：主要是排队等 slot，不是 prefill 计算（详见文档 03）。
- 整个 sweep 都没有触发服务端 184 的上限，所以没有看到“服务端开始拒绝/排队”的硬拐点；拐点来自 CUDA graph。

---

## 6. 怎么提高并发上限

### 6.1 提高 mamba slot 数

```bash
--mamba-full-memory-ratio 0.9      # 默认 0.9；可调节 mamba 池占比
--max-mamba-cache-size 256         # 直接指定 slot 数（需足够显存）
--mamba-ssm-dtype bfloat16         # ssm state 从 fp32 减半，slot 数约可翻倍
```

- 代价：mamba state 占更多显存，KV pool 相应变小。
- 如果模型层数/结构不变，`--mamba-ssm-dtype bfloat16` 是最省显存的翻倍方式（需确认精度可接受）。

### 6.2 提高 KV 容量

- 提高 `--mem-fraction-static`（例如 0.85~0.90），给 KV/mamba 更多空间。
- 降低 CUDA graph 显存（减少 max bs）可以换更多 KV，但会牺牲 decode 性能。
- 关闭不需要的功能（例如减小 context length）也能释放 KV。

### 6.3 降低每请求 token 数

- 并发上限对 ISL+OSL 敏感：`max_running ≈ min(184, 328587/(ISL+OSL))`。
- 长上下文场景（ISL+OSL > 1786）会先撞 KV 上限，而不是 184。

---

## 7. 怎么自己验证

启动后看这几行：

```bash
grep -E "Load weight end|Mamba Cache is allocated|KV Cache is allocated|Memory pool end|max_total_num_tokens|max_running_requests is capped" logs/server/server.log
```

benchmark 期间看：

```bash
grep -E "Prefill batch|Decode batch" logs/server/server.log | tail
```

重点看 `#running-req` 是否接近 184、`full token usage` / `mamba usage` 的比例，以及是否出现 `KV cache pool is full. Retract requests.`（触发 retraction 说明 KV 真的不够了）。

---

## 8. 结论

1. 当前 Qwen3.5-0.8B / 12GB 配置下，**并发上限 184 由 mamba state cache 决定**，不是 KV。
2. KV 每 token 12 KiB，328,587 token 的池子只会在 ISL+OSL > ~1786 时成为瓶颈。
3. Sweep 里并发 16 的吞吐回落不是并发/显存问题，而是 CUDA graph max bs=8 导致的 eager 回退。
4. 提高并发优先考虑 mamba 参数（`--max-mamba-cache-size` / `--mamba-ssm-dtype bfloat16`），其次才是 KV 和 `mem-fraction-static`。
