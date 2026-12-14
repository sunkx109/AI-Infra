# 07 · 并行策略：TP / DP / EP 与 CUDA Graph 回退

> 代码版本：`/home/sunkx/sglang`，v0.5.21 分支，commit e161bd126
> 范围：单引擎内的并行维度关系（TP / DP / EP / MoE-TP）、两种 DP 模式、Hybrid EP+TP、
> decode 并发超过 CUDA Graph max bs 时的执行路径、以及吞吐扩展的结论

本文回答：

- TP、DP、EP 三者到底是什么关系？`TP×DP=EP` 对吗？
- `enable-dp-attention` 下开 EP，是不是 `TP=EP`？
- `ep_size` 可以比 `tp_size` 小吗？“小 EP 内部切 TP”是什么意思？
- 并发超过 `cuda_graph_max_bs_decode` 时是全 eager 还是部分 graph + 部分 eager？
- 想把 DP 调大来线性提升 MoE 吞吐，能不能做到？vLLM 那边为什么不行？

---

## 1. 一句话结论

| 问题 | 结论 |
|---|---|
| GPU 数与 TP/PP | 单引擎 `world_size = tp_size × pp_size` |
| DP 与 TP（DP attention） | `dp_size × attn_tp_size = tp_size`，DP 在 TP 内部切分区，不额外加卡 |
| 普通 DP（非 dp-attention） | 每个 DP rank 一个独立副本，总 GPU = `dp_size × tp_size × pp_size` |
| EP 与 TP | `ep_size ≤ tp_size`；DeepEP 等 A2A 后端强制 `ep_size == tp_size` |
| `enable-dp-attention` + DeepEP EP | `ep_size == tp_size == dp_size × attn_tp_size`，EP 跨全部 DP 分区 |
| `ep_size < tp_size` | 仅 `moe_a2a_backend=none` 支持，MoE 权重按 EP × MoE-TP 二维切分 |
| 并发 > graph max bs | **整个 batch** 退化为 eager，没有部分 graph/部分 eager；step 之间切换 |
| DP 调大线性扩吞吐 | DP attention 不行（固定 GPU 数、次线性）；普通 DP / 多实例副本可以（随总卡数线性） |

---

## 2. 基础公式与并行层级

```
world_size   = tp_size × pp_size

attn_dp_size = dp_size if enable_dp_attention else 1
attn_tp_size = tp_size // attn_dp_size // attn_cp_size

moe_tp_size  = tp_size // ep_size // moe_dp_size
```

并行层级注释（`python/sglang/srt/entrypoints/engine.py:1836`）：

```text
Attention: Global(TP) -> DP -> ATTN_CP -> ATTN_TP (innermost)
MoE:       Global(TP) -> MOE_DP -> EP -> MOE_TP (innermost)
```

| 参数 | 作用 | 切分对象 |
|---|---|---|
| `--tp-size` | 单引擎实例的世界规模基础 | 权重 / 计算（attention + dense + MoE） |
| `--pp-size` | 流水线阶段数 | 层 |
| `--dp-size` | 请求 / scheduler 分区（或独立副本） | 请求队列、KV cache、batch |
| `--ep-size` | MoE 专家集合分片 | 专家权重 |
| `--enable-dp-attention` | 把 attention 数据并行嵌进 TP 世界 | attention 层 |

**关键记忆**：TP 是总盘子，DP-attention 是在盘子里分 scheduler 分区，EP 是在盘子（整个 TP 世界）里分专家。
`tp_size` 和 `dp_size` 描述的是同一批 GPU，不是两层各若干张 GPU。

---

## 3. 两种 DP 模式

### 3.1 DP attention（`--enable-dp-attention`）

- 源码路径：`data_parallel_controller.py:199` → `launch_dp_attention_schedulers`（`570-593`）。
- 总 GPU 数仍是 `tp_size × pp_size`，`dp_size` 必须整除 `tp_size`。
- 每个 DP rank 有独立的 scheduler、请求、KV cache、decode batch；
  attention 在每个 DP 分区内按 `attn_tp_size = tp_size / dp_size` 做 TP。
- MoE 层通过 EP（或 MoE-TP）共享整个 `tp_size` 世界，
  **所有 DP 分区在 MoE 层和 MLP-sync 处耦合**。
- `--chunked-prefill-size` 会按 `dp_size` 均分（`server_args.py:6633-6635`）。

典型 DeepSeek / Qwen MoE 部署形态：

```
--tp-size 8 --dp-size 8 --enable-dp-attention --ep-size 8 --moe-a2a-backend deepep
```

- `attn_tp_size = 1`，8 个 DP 分区各路一个 scheduler
- `ep_size = 8 = tp_size`，EP 组 = 全部 8 张卡（跨 8 个 DP 分区）

### 3.2 普通 DP（不开 `--enable-dp-attention`）

- 源码路径：`data_parallel_controller.py:370-392` → `launch_dp_schedulers`。
- `for dp_rank in range(dp_size)` 启动 `dp_size` 个独立的 TP 组线程，
  每个副本独立 NCCL port，`base_gpu_id += tp_size * pp_size`。
- 每个 DP rank 是一份完整模型副本，总 GPU = `dp_size × tp_size × pp_size`。
- EP 组只在副本内部形成（`ep_size ≤ tp_size`），副本间零模型通信，
  DP controller 只负责请求分发与负载均衡。
- 多机 plain DP 被断言禁止（`server_args.py:9059`），多机应部署多个独立实例 + 外部 LB。

### 3.3 对比

| 维度 | 普通 DP | DP attention |
|---|---|---|
| 总 GPU | `dp_size × tp_size × pp_size` | `tp_size × pp_size` |
| 副本间通信 | 无 | 共享 TP world，MoE/MLP-sync 耦合 |
| EP 组范围 | 副本内部 | 整个 TP world（DeepEP 下 `ep_size = tp_size`） |
| attention 权重 | 每副本独立一份 | 每个 DP 分区内复制（`attn_tp=1` 时每卡一份完整 attention 权重） |
| 多机 | 仅单机（断言限制） | 支持 |
| 吞吐扩展 | 随副本数 / 总 GPU 近似线性 | 固定 GPU 数下次线性，靠降通信/降延迟提利用率 |

---

## 4. EP 与 TP 的关系

### 4.1 标准配置：`ep_size == tp_size`

- 使用 `deepep`、`mooncake`、`nixl`、`mori`、`pplx`、`ascend_fuseep` 时，
  `_a2a_ep_size`（`arg_groups/overrides.py:2576-2586`）会自动把 `ep_size` 调整为 `tp_size`，
  即使命令行传了更小的值也会被覆盖并打印 info 日志。
- 文档明确：这些后端只支持 `ep_size = tp_size`
  （`docs/docs/advanced_features/expert_parallelism.mdx:75`）。
- 此时 `moe_tp_size = 1`，每个 rank 持有 `num_experts / ep_size` 个完整专家。
- DP attention 下注意：这里的 `tp_size` 是**全局 `--tp-size`**，不是每个 DP 分区的 `attn_tp_size`：

```text
ep_size == tp_size == dp_size × attn_tp_size
```

### 4.2 混合模式：`1 < ep_size < tp_size`

**仅 `--moe-a2a-backend none`（All-Reduce / All-Gather 分发）支持。**

权重视角是二维切分：

- EP 维：专家集合分成 `ep_size` 份，每 rank 持有 `num_experts / ep_size` 个专家；
- MoE-TP 维：每个专家的 `intermediate_size` 再切成 `moe_tp_size = tp_size / ep_size / moe_dp_size` 份。

结构视角：**EP 组与 MoE-TP 组是正交交叉的网格，不是嵌套子组**
（`parallel_state.py:2560-2580`）。以 `tp=8, ep=4, moe_tp=2, moe_dp=1` 为例：

```text
EP groups:      [0, 2, 4, 6]     [1, 3, 5, 7]        # 固定 MoE-TP 位置，跨 EP rank
MoE-TP groups:  [0, 1]  [2, 3]  [4, 5]  [6, 7]      # 固定 EP rank，跨 MoE-TP 位置
```

rank 编号分解为 `ep_rank = r // moe_tp_size`、`moe_tp_rank = r % moe_tp_size`；
每个 rank 同时属于一个 EP 组和一个 MoE-TP 组，EP 组的成员落在不同的 MoE-TP 组里。

通信方式（backend `none`）：

1. DP attention 下先把各 DP 分区的 token 跨整个 TP 组 all-gather（MLP-sync）；
2. 每个 rank 用本地专家映射只算自己 EP 分片内的专家（`token_dispatcher/standard.py:187-215`），
   且只算自己 `moe_tp_rank` 的中间维分片；
3. 最后在整个 TP 组做 `tensor_model_parallel_all_reduce`
   （`fused_moe_triton/layer.py:1505-1506`），合并 TP 分片并累加不同 EP 分片上的专家输出。

所以混合模式没有 token all-to-all，通信是跨整个 TP 组的 all-gather + all-reduce，
通信量随 `tp_size` 增长，扩展性不如 `ep_size = tp_size` + DeepEP。

### 4.3 约束与限制

| 约束 | 位置 |
|---|---|
| `tp_size % ep_size == 0` | `moe_ep_setup.py:136`（量化路径显式检查）；`moe_tp_size` 须整除 |
| `num_experts % ep_size == 0` | `fused_moe_triton/layer.py:301` |
| `intermediate_size % moe_tp_size == 0` | `fused_moe_triton/layer.py:308` |
| `ep_size × moe_dp_size ≤ tp_size`，两者 >1 时须 `== tp_size` | `server_args.py:6526-6533` |
| `deepep` 需 `ep_size > 1` | `overrides.py:1878-1883` |
| `flashinfer_cutlass` / `flashinfer_cutedsl` 要求 `ep_size ∈ {1, tp_size}` | `server_args.py:6688-6703` |
| Triton kernel MoE / FP8、MXFP8 Cutlass MoE 只支持 `ep_size == 1` | `server_args.py:5543, 6759` |
| Elastic EP、DWDP 强制 `ep_size == dp_size == tp_size` | `server_args.py:6580-6587, 7165-7172` |
| `ep_size = 1` 即不启用 EP，MoE 为纯 TP（`moe_tp_size = tp_size`） | `parallel_state.py:2528` |
| `ep_size > tp_size` 不支持 | EP 组只在 TP world 内构成 |

---

## 5. 典型 8 卡配置速查

| 启动参数 | DP 分区 | 每分区 `attn_tp` | `ep_size` | `moe_tp` | 总 GPU | 说明 |
|---|---|---:|---:|---:|---:|---|
| `--tp 8 --ep 8 --moe-a2a-backend deepep` | 1 | 8 | 8 | 1 | 8 | 纯 TP + EP |
| `--tp 8 --dp 8 --enable-dp-attention --ep 8 --moe-a2a-backend deepep` | 8 | 1 | 8 | 1 | 8 | DeepSeek 典型：attention DP，MoE EP 跨全 8 卡 |
| `--tp 8 --dp 4 --enable-dp-attention --ep 8 --moe-a2a-backend deepep` | 4 | 2 | 8 | 1 | 8 | 4 个 DP 分区，每分区 attention TP=2 |
| `--tp 8 --ep 4 --moe-a2a-backend none` | 1 | 8 | 4 | 2 | 8 | 混合 EP+TP，两个交错 EP 组 |
| `--tp 8 --dp 2`（普通 DP） | 2 个独立副本 | 每副本 8 | 每副本 ≤8 | 每副本内定 | 16 | 2 个完整副本，线性扩吞吐 |
| `--tp 8 --dp 4 --enable-dp-attention --ep 1` | 4 | 2 | 1（不启用 EP） | 8 | 8 | MoE 纯 TP，跨全 TP 世界耦合 |

---

## 6. CUDA Graph 与并发超过 `cuda_graph_max_bs_decode`

### 6.1 按整个 batch 二选一

一个 decode step 的所有请求组成一个批次，`forward` 分发只有一次二选一
（`python/sglang/srt/model_executor/model_runner.py:1666-1737`）：

```python
can_run_graph = bool(
    mode_check()                                   # decode / cuda graph 模式
    and self.decode_cuda_graph_runner
    and self.decode_cuda_graph_runner.can_run_graph(forward_batch)
)
if can_run_graph:
    ret = self.decode_cuda_graph_runner.execute(...)   # 整个 batch replay
    return ...
...
ret = self.eager_runner.execute(...)                   # 整个 batch eager
```

**不存在“一部分请求走 graph、一部分走 eager”**：CUDA graph 是固定 shape 的整批 replay，
没有部分覆盖机制。

### 6.2 判断条件

`decode_cuda_graph_runner.py:620`：

```python
is_bs_supported = (
    self.backend.can_run(forward_batch, graph_key)
    if self.disable_padding
    else cuda_graph_bs <= self.max_bs
)
```

- `self.max_bs` 是 decode graph 捕获的最大 bucket；
- 默认（`--disable-cuda-graph-padding=False`）：`<= max_bs` 时向上对齐到最近 bucket 回放；
- 开启 `--disable-cuda-graph-padding`：需要 backend 精确匹配（或对应 shape 的 graph）。

因此：

- `--max-running-requests` 可以大于 `--cuda-graph-max-bs-decode`；
- 超过 graph max bs 的 step 整批退化为 eager，**结果正确但变慢**；
- eager runner 的静态缓冲区按 `mr.max_running_requests` 分配（`eager_runner.py:106`），
  不会因并发大于 graph 上限而溢出；
- 后续 step 并发回落到 `<= max_bs` 时自动切回 graph——切换发生在 **step 之间**。

### 6.3 DP attention 下的额外耦合

- `cuda_graph_bs` 在 DP + `require_mlp_tp_gather` 时取各 DP rank 请求数的最大值
  （`decode_cuda_graph_runner.py:_max_dp_batch_size`）。
- 任一 DP rank 超过 `max_bs`，所有 rank 该 step 一起回退 eager
  （`forward_batch.can_run_dp_cuda_graph` 取各 rank 最小值，MLP-sync 集合通信必须一致）。

---

## 7. 想把 DP 调大线性提升 MoE 吞吐，能不能做到？

### 7.1 DP attention：不能线性，本质次线性

- `dp_size` 调大不增加 GPU 算力，只是把同一批 `tp_size` 张卡切成更多 scheduler 分区并减小 `attn_tp_size`。
- MoE 层 EP 组仍建立在 `tp_size = dp_size × attn_tp_size` 的整个世界上，
  所有 DP 分区通过 EP all-to-all 或 MoE-TP collective 耦合，MLP-sync 每步全局同步，最慢 rank 拖累全体。
- 这与 vLLM 的 `EP = DP × TP` 耦合本质相同。
- 收益来自：去掉 attention TP all-reduce、更小的 decode batch、更低延迟、更好的调度与负载均衡；
  吞吐是次线性优化，不会随 `dp_size` 成比例增长。
- 可用的单引擎优化：`--moe-a2a-backend` 选择、EPLB 专家负载均衡、TBO 通信计算重叠、
  Elastic EP（当前要求 `ep=dp=tp`），但不改变“所有 DP 分区共享 MoE 层”的结构。

### 7.2 普通 DP / 多实例：可以近似线性

- 每个 DP rank 是独立引擎副本，自带 `tp_size` 卡和独立 EP 组，副本间零计算通信；
- 增加 `dp_size` 即增加 `dp_size × tp_size` 张卡，理论吞吐线性增长；
- 实际损失只来自：DP controller 负载均衡、共享 tokenizer/前端、副本固定启动/显存开销；
- 前提：模型在单副本内要装得下（副本内可用 TP/PP/EP 切分）；
  多机场景直接部署多个独立实例 + 外部 LB，效果等同且更解耦。

### 7.3 结论表

| 扩展方式 | 扩展单元 | 副本间独立 | MoE 吞吐随 DP 线性 |
|---|---|---|---|
| DP attention（单引擎内切 `tp_size`） | 固定 `tp_size` 卡内切分区 | 否，EP 跨全部 `dp × attn_tp` | 否，次线性 |
| 普通 DP / 独立实例 | 每副本 `tp_size` 卡 | 是，EP 只在副本内 | 是（随总卡数线性，受 LB/前端影响） |

---

## 8. 代码索引

| 主题 | 位置 |
|---|---|
| 并行层级注释、rank 计算 | `entrypoints/engine.py:1830-1846` |
| attention DP/TP 公式 | `layers/dp_attention.py:322-335` |
| MoE 组 rank 布局（EP / MoE-TP / MoE-DP） | `distributed/parallel_state.py:2440-2610` |
| EP 组交错的 rank 构造 | `distributed/parallel_state.py:2560-2580` |
| A2A 后端强制 `ep_size = tp_size` | `arg_groups/overrides.py:2576-2586` |
| EP 相关断言与限制 | `server_args.py:6509-6542, 6688-6703, 7165-7172` |
| 两个 DP 模式的启动分支 | `managers/data_parallel_controller.py:199-210, 364-392, 570-593` |
| 普通 DP 多机限制 | `server_args.py:9059` |
| 混合 EP+TP 专家映射与分发 | `layers/moe/token_dispatcher/standard.py:101-255` |
| 专家切分与维度断言 | `layers/moe/fused_moe_triton/layer.py:277-309` |
| MoE 末尾 all-reduce | `layers/moe/fused_moe_triton/layer.py:1505-1506` |
| decode forward 分发（graph vs eager） | `model_executor/model_runner.py:1666-1737` |
| graph 可运行判断 | `model_executor/runner/decode_cuda_graph_runner.py:583-660` |
| DP graph bs 取最大值 | `model_executor/runner/decode_cuda_graph_runner.py:610-627` |
| eager 缓冲区按 max_running_requests 分配 | `model_executor/runner/eager_runner.py:106-129` |
| capture bucket 选择与裁剪 | `model_executor/runner/base_cuda_graph_runner.py:68-103` |

---

## 9. 常见误区 FAQ

**Q1：TP × DP = EP 吗？**
不是。`dp_size × attn_tp_size = tp_size`；A2A 后端下 `ep_size = tp_size`，不是 `tp_size × dp_size`。
`tp_size=8, dp=8, ep=8` 时 `tp × dp = 64 ≠ ep`。

**Q2：`enable-dp-attention` 下开 EP，是每个 DP 分区内各自 EP 吗？**
不是。EP 组建立在全局 `tp_size` 世界上，跨所有 DP 分区：
`ep_size = tp_size = dp_size × attn_tp_size`。

**Q3：`ep_size < tp_size` 可行吗？**
可以，但仅 `--moe-a2a-backend none`；DeepEP 等 A2A 后端会被自动改成 `ep_size = tp_size`。
此时 MoE 权重按 EP × MoE-TP 二维切分，通信是跨整个 TP 组的 all-gather + all-reduce。

**Q4：“小 EP 内部切 TP”对吗？**
权重语义上对（专家按 EP 分片，专家内 intermediate 维度按 `moe_tp` 切）；
但通信组不是嵌套的：EP 组与 MoE-TP 组正交交叉，每个 rank 同时属于两者。

**Q5：并发超过 `cuda_graph_max_bs_decode` 会只对超出的请求 eager 吗？**
不会。判断是整 batch 粒度，超过时该 step 整个 batch 走 eager；下一 step 并发回落后再切回 graph。

**Q6：DP attention 想扩吞吐，是不是把 `--dp-size` 继续调大就行？**
不是。总 GPU 不变时只提升利用率/降延迟；要线性扩吞吐应用普通 DP / 多实例副本，按副本加卡。

**Q7：普通 DP 和 `ep_size = tp_size` 冲突吗？**
不冲突。普通 DP 的每个副本在自己的 `tp_size` 世界内用 `ep_size = tp_size`，副本之间独立。
例如 `--tp 8 --ep 8 --dp 2 --moe-a2a-backend deepep`（不开 `enable-dp-attention`）是 2 个独立 8 卡副本，共 16 卡。
