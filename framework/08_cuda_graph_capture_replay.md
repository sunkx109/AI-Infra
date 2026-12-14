# 08 · SGLang CUDA Graph 的 Capture 与 Replay 解析

> 代码版本：`/home/sunkx/sglang`，v0.5.21 分支，commit e161bd126
> 范围：decode / prefill 两阶段的 CUDA Graph 配置、capture 流程、replay 流程、收益与代价，
> 以及“是不是所有时候开 CUDA Graph 都有好处”
> 关联文档：`05_cuda_graph_max_bs.md`（bucket 与 padding 实测）、`06_max_running_requests_vs_cuda_graph.md`（并发上限与回退）、`07_parallel_strategy.md`（DP-attention 下的 graph 判断）

本文回答：

- SGLang 的 CUDA Graph 是怎么 capture 出来的？静态 buffer、shape key、warmup、内存池分别做什么？
- replay 时每一步到底做了什么？哪些东西在 graph 里、哪些还在 Python 里？
- decode 和 prefill 的 graph 后端有什么区别（`full` / `breakable` / `tc_piecewise`）？
- 开 CUDA Graph 到底省了什么？代价是什么？
- 是不是所有时候开都有好处？什么场景应该关或调小？

---

## 1. 一句话结论

| 问题 | 结论 |
|---|---|
| CUDA Graph 的本质 | 把一整段 GPU kernel 序列录制为可重复执行的图，之后一次 `graph.replay()` 提交，消除逐 kernel 的 CPU launch 开销和 Python 调度 |
| 最大受益场景 | **decode**：每步请求数小、单 kernel 计算量小、层数多，launch/CPU 开销占比高，GPU 容易空转 |
| 受益有限场景 | prefill 大 batch / 长序列：kernel 大、GPU 计算饱和，launch 开销占比低；且 token 维度形状多变，padding 浪费可能抵消收益 |
| 代价 | 显存（静态 buffer + 私有内存池 + 多 bucket / LoRA variant / prefix chunk 变体）、启动 capture 时间、padding 空转、不支持动态特性的回退 |
| 是否总是有益 | **不是**。需要按 decode/prefill、并发/负载、模型与功能兼容性、显存余量分别判断；decode 默认几乎总是值得开，prefill 默认用 breakable 且收益小得多 |

本地实测（Qwen3.5-0.8B，单卡 RTX 5070 12GB，见 `05`/`06` 文档）：

| 配置 | 输出吞吐 | TPOT | graph 显存 |
|---|---:|---:|---:|
| decode graph `max_bs=8`，并发 16（超出回退） | 1253.9 tok/s | 10.94 ms | 0.10 GB |
| decode graph `max_bs=16`，并发 16（走 graph） | 2213.6 tok/s（+76%） | 5.33 ms（−51%） | 0.12 GB |

同一模型只是把并发从 graph 覆盖范围内挪到范围外，性能差接近一倍——这就是 decode stage launch 开销的量级。

---

## 2. 为什么需要 CUDA Graph：收益来源

### 2.1 正常 eager 执行的一段 decode

一个 decode step 在前向里要跑：

- 每一层：RMSNorm、QKV 投影、RoPE、attention、KV 写入、o_proj、MoE gate/topk、专家 GEMM、共享专家、all-reduce ……
- 24 层模型轻松几十到上百个 kernel；大 MoE 模型可达数百个。

eager 模式下每一步都要：

1. Python 走一遍模型代码（dispatch、shape 推导、metadata 计算）；
2. 逐个调用 CUDA kernel launch（每个 launch 几 μs 的 CPU/driver 开销）；
3. 每层可能触发 allocator 分配/复用中间 tensor。

decode 时 batch 小、每个 kernel 在 GPU 上只跑几十 μs 甚至更短，CPU launch 慢于 GPU 消费时，GPU 流水线上就会出现气泡（kernel 间空隙），TPOT 被 launch 开销拉高。

### 2.2 CUDA Graph 省掉的东西

- **kernel launch 合并**：capture 时把整段 GPU 工作录成一个图；replay 只调用一次 `cudaGraphLaunch`（`FullCudaGraphBackend.replay` → `self._graphs[shape_key].replay()`，`full_cuda_graph_backend.py:144-151`），GPU 内部按记录的依赖连续执行，kernel 间不再等 CPU 逐个提交。
- **免掉 Python 前向**：replay 时不再执行模型 Python 代码（模型 forward 已在 capture 时固化），只保留必要的 batch 准备和 attention metadata 更新。
- **静态地址与缓冲区**：输入/输出/中间 tensor 地址在 capture 时固定，replay 前只需把新数据 D2D 拷进静态 buffer（`load_batch`），CUDA kernel 参数中的指针不用重新打包；
- **avoid allocator churn**：graph 使用私有内存池，中间 tensor 的分配在 capture 时一次性完成，replay 不触发 PyTorch 分配器；
- **CPU/GPU 重叠更好**：replay 一次异步提交后就返回，CPU 可以立即去准备下一步调度/下一批输入（配合 overlap scheduler），GPU 侧不会因 CPU 忙而断流。

### 2.3 不省的东西

- **不减少数学计算量**：FLOPs 一样，padding 还会增加额外 FLOPs；
- **不减少通信量**：TP/EP 的 all-reduce、all-to-all、DeepEP dispatch/combine 仍在图里执行；
- **不消除 Python 的所有开销**：attention metadata 的 `init_forward_metadata_out_graph`、batch 拷贝、DP padding 等仍在 replay 外由 Python/CPU 执行（`decode_cuda_graph_runner.py:1310-1328`）。

---

## 3. 整体架构与代码地图

### 3.1 配置层

`CudaGraphConfig` 按阶段（decode / prefill）各有一个 `PhaseConfig`（`model_executor/cuda_graph_config.py`）：

- `backend`：`full` / `breakable` / `tc_piecewise` / `disabled`；
- `max_bs`、`bs`：捕获的最大尺寸与显式 bucket 列表；
- prefill 额外有 `full_prefill_max_req`、`full_prefill_prefix_chunk_tokens`（仅 `full` prefill 使用）；
- `tc_compiler`：`tc_piecewise` 使用（`eager` / `inductor`）。

默认值（`default_cuda_graph_config()`）：

| 阶段 | 默认 backend | 说明 |
|---|---|---|
| decode | `full` | 整步模型 forward 捕获为一张图 |
| prefill | CUDA 上 `breakable`，其他平台 `tc_piecewise` | breakable 分段捕获，attention/mamba 边界可断点 eager |

CLI 入口（`server_args.py:1828-1910`）：

- `--cuda-graph-backend-decode / --cuda-graph-backend-prefill`
- `--cuda-graph-max-bs-decode / --cuda-graph-max-bs-prefill`
- `--cuda-graph-bs-decode / --cuda-graph-bs-prefill`
- `--cuda-graph-config '<JSON>'`（最高优先级）
- `--disable-cuda-graph`（全局关）、`--disable-decode-cuda-graph`、`--disable-prefill-cuda-graph`
- `--disable-cuda-graph-padding`
- `--debug-cuda-graph`（breakable 下插断点逐步 eager，用来排查 capture/replay 问题）

### 3.2 Runner 与 Backend 分层

```
ModelRunner
 ├── DecodeCudaGraphRunner (runner/decode_cuda_graph_runner.py)
 │     ├── 静态输入 buffer + CudaGraphBufferRegistry
 │     ├── capture_bs bucket 列表、shape key
 │     ├── load_batch / execute
 │     └── backend: FullCudaGraphBackend / BreakableCudaGraphBackend
 └── PrefillCudaGraphRunner (runner/prefill_cuda_graph_runner.py)
       ├── 静态输入 buffer
       └── backend: BreakableCudaGraphBackend / FullCudaGraphBackend / TcPiecewiseCudaGraphBackend
```

职责划分：

- **Runner**（`BaseCudaGraphRunner` 子类）：管多形状/多阶段的公共逻辑——静态缓冲区、bucket 选择与 padding、capture 循环、`load_batch` 拷贝、replay 前 metadata 准备、输出切片；
- **Backend**（`BaseCudaGraphBackend` 子类）：只管“怎么录制、怎么回放”——`capture_session` / `capture_one` / `can_run` / `replay_session` / `replay` / `cleanup`（`runner_backend/base_cuda_graph_backend.py`）。

---

## 4. Capture 流程（以 decode `full` 后端为主）

### 4.1 第一步：确定 capture 的 shape 列表

调用链：`ServerArgs._handle_gpu_memory_settings` 确定 `max_bs` 默认值 → `_generate_decode_cuda_graph_batch_sizes(max_bs)`（`server_args.py:5083`）生成 bucket → `get_batch_sizes_to_capture`（`runner/base_cuda_graph_runner.py:68-103`）做对齐过滤。

`max_bs` 默认值随模型/显存/并行配置而定，常见为 256 / 512 / 160；默认非 speculative bucket：

```text
[1, 2, 4, 8, 12]
+ range(16, 257, 8)      # 16, 24, ..., 256
+ range(272, 512, 16)
+ range(512, max_bs+1, 32)
# 最后若 max_bs 不在列表里再补上 max_bs
```

`get_batch_sizes_to_capture` 还做三件事：

1. `moe_runner` 相关 / attention 对齐过滤：`bs * alignment_width % mul_base == 0`，其中 `mul_base` 来自 `get_cuda_graph_batch_size_alignment`（TBO ×2、`require_gathered_buffer` 时 × `attn_tp_size`、CP 对齐）；
2. 超过 `req_to_token_pool.size` 的 bucket 裁掉；
3. 若配置的 `max(capture_bs) > num_max_requests`（例如 `--max-running-requests` 很小），补一个 `num_max_requests` 对齐后的 bucket。

最终 `self.max_bs = max(self.capture_bs)`，后续“是否可走 graph”和缓冲区尺寸都以它为准。

**speculative decoding** 时 bucket 更密（1~8 每 1 步、10~32 每 2 步……），且 `captured_req_width` 是每请求 token 数（如 MTP topk 宽度），不是 1。

### 4.2 第二步：初始化静态资源

`DecodeCudaGraphRunner.__init__`（`decode_cuda_graph_runner.py:194-410`）：

1. `captured_req_width = model_runner.decode_num_tokens_per_req(...)`：每请求 token 数（普通 decode =1，spec = draft token 数，dLLM = block size）；
2. 确定 `capture_forward_mode`：普通 decode 为 `DECODE`，spec 为 `TARGET_VERIFY`，dLLM 为 `DLLM_EXTEND`；
3. `attn_backend.init_cuda_graph_state(self.max_bs, self.max_num_token)`：让 attention backend 分配 CUDA graph 所需的静态 metadata；
4. 创建 `DecodeInputBuffers`（`max_bs × req_width` 的 input_ids / positions / req_pool_indices / seq_lens / out_cache_loc / mamba_track / encoder_lens / spec_info 等），然后 `share_buffers()`；
5. `build_decode_registry(...)` 把上述存储包装成 `CudaGraphBufferRegistry`（slot 带 padding policy：`FILL_SENTINEL` / `ZERO` / `FOREACH_COPY` 等），与捕获时 tensor 地址一致；
6. LoRA：`lora_manager.init_cuda_graph_batch_info(max_bs_in_cuda_graph=self.max_bs, ...)` 初始化图内 LoRA metadata；
7. `self.backend = resolve_decode_backend(self)`；
8. `with model_capture_mode(): self.capture()`。

### 4.3 第三步：遍历 bucket 捕获

`DecodeCudaGraphRunner.capture()`（约 `decode_cuda_graph_runner.py:970-1030`）：

- 先调用 `self.warmup()`：跑一次 dummy forward，完成 kernel 加载、flashinfer autotune 等一次性开销（`BaseRunner.warmup`，全局只做一次）；
- `freeze_gc` 暂停 GC 减少 capture 抖动；
- **按 bucket 从大到小捕获**：大 shape 先捕获，后续小 shape 可复用同一块私有内存池中的显存；
- 对每个 bucket：
  - 若开启 `--enable-torch-compile` 且 `bs <= torch_compile_max_bs`，用 `torch_compile_decoration.patch_model(...)` 包装；
  - LoRA 开启时按 LoRA variant 再循环一遍（每种 adapter 组合一套图）；
  - 调 `capture_one_shape(bs, forward, stream_idx, variant_label)`。

`capture_one_shape`（`decode_cuda_graph_runner.py:1032-1135`）：

1. `capture_prepare(bs, ...)` 构造 dummy `ForwardBatch`：用 `seq_len_fill_value`（不为 0，确保 attention kernel 路径被捕获）、全 0 `req_pool_indices` 等，并且 `batch_size = bs`、`num_tokens = bs × captured_req_width`；
2. 在 `forward_context(ForwardContext(attn_backend=...))` 下准备 TBO、LoRA batch；
3. `attn_backend.init_forward_metadata_out_graph(forward_batch, in_capture=True)`：初始化图外静态 metadata；
4. 定义 `run_once()` closure：`init_forward_metadata_in_graph` → `_plant_war_read_done_node` → `set_dp_buffer_len` → `forward(input_ids, positions, forward_batch, ...)` → `capture_tail_hooks`；
5. `self.deepep_adapter.capture(...)`：DeepEP 相关的 capture 适配；
6. 生成 `shape_key = _make_graph_key(graph_size(bs, num_tokens), stream_idx, lora_variant)`；
7. 调 `backend.capture_one(shape_key, run_once, post_warmup_hook=...)`。

### 4.4 第四步：Backend 真正录制

`FullCudaGraphBackend.capture_one`（`runner_backend/full_cuda_graph_backend.py:88-135`）：

```python
for _ in range(2):                     # 两次 warmup
    device_module.synchronize()
    tp_group.barrier()
    forward_fn()
    post_warmup_hook()                 # 例如 attention backend 重置 warmup 污染的状态

graph = torch.cuda.CUDAGraph()
with graph_ctx(cuda_graph=graph, pool=self._pool, stream=self._capture_stream):
    out = forward_fn()

self._graphs[shape_key] = graph
self._outputs[shape_key] = out
```

几个关键点：

- **capture 前 2 次 warmup**：确保 kernel 已加载、cublas/DeepGEMM 等一次性初始化完成，避免把一次性初始化记录进图，也避免第一次运行的真实分配地址进入图外；
- **capture stream**：`capture_session` 中从 `graph_capture()` 取专用 stream，并设置 `set_graph_pool_id`（NCCL/pynccl 分配需要感知 graph pool id）；
- **共享内存池**：`get_or_create_global_graph_memory_pool(device_module)` 是进程级单例（`runner_utils/pool.py`），prefill 和 decode 的图共用同一块 graph private pool；由于两个阶段不会同时 replay，实际显存占用约等于较大那个阶段的所有图叠加后的池大小，而不是两者相加；
- **输出对象被保存**：`self._outputs[shape_key] = out`；replay 后直接返回这个 tensor 对象（`replay()` 返回 `self._outputs[shape_key]`），其数据已被 graph 原地写新。所以调用方必须先消费/拷贝完再下一步 replay，不能长期持有旧输出引用。

### 4.5 Breakable（prefill 默认）与 tc_piecewise 的区别

**BreakableCudaGraphBackend**（`breakable_cuda_graph_backend.py`）：

- 不是整模型一张图，而是把模型切成多个 `torch.cuda.CUDAGraph` 段，在 attention / mamba 等层边界插入断点（`eager_on_graph` 装饰器）；
- replay 时通过 `replay_session()` 打开“breakable 标志”，断点处的 Python/metadata 逻辑在段与段之间 eager 执行；
- attention metadata 在 replay 时于图外重新计算（`init_forward_metadata_for_breakable_cuda_graph_capture` / `prepare_forward_metadata_for_breakable_cuda_graph_replay`，`prefill_cuda_graph_runner.py:958-1010`);
- 支持多请求 prefill：用一个 request slot 捕获 transformer body，replay 时把 live batch 的 metadata 塞进去；LM head/logits 尾巴在捕获体外部执行（`_uses_eager_prefill_tail`）；
- 输出写入共享输出 buffer（`_shared_output_buffer`），按行数切片；
- 支持 `--debug-cuda-graph`：断点更细，全部 eager 执行但仍走 capture/replay 路径，便于定位是哪一步不兼容 graph。

**TcPiecewiseCudaGraphBackend**：`torch.compile` 包裹模型，编译/捕获分片留在 torch.compile 内部缓存，按 shape 取用。

**Dedup**（`cuda_graph_dedup_mixin.py`，环境变量 `SGLANG_ENABLE_CUDA_GRAPH_DEDUP`，默认关）：

- 对多个 shape/变体捕获出来的 graph 计算节点签名，签名相同的复用同一个 `CUgraphExec`，通过 `cudaGraphExecUpdate` 在不同 raw graph 之间切换；
- 目的：多 bucket（特别是 `disable_cuda_graph_padding` 时每个 bs 一张图）或多 LoRA variant 时减少 instantiate 开销和显存。

---

## 5. Replay 流程

### 5.1 入口判断：这一 batch 能不能走 graph

`model_runner.py:_forward_raw`（`1661-1737`）每个 step 先算：

```python
can_run_graph = bool(
    mode_check()                         # decode / cuda graph forward mode
    and self.decode_cuda_graph_runner
    and self.decode_cuda_graph_runner.can_run_graph(forward_batch)
)
```

能走 graph 就直接 `decode_cuda_graph_runner.execute(...)` 并返回，**整个 batch 一起走 graph**；否则整批走 `eager_runner.execute(...)`（不会部分 graph 部分 eager）。

`DecodeCudaGraphRunner.can_run_graph`（`decode_cuda_graph_runner.py:583-660`）检查：

- `forward_batch.replace_embeds is not None` → False；
- speculative ragged verify 特殊布局判断；
- spec 每请求 token 宽度必须等于 `captured_req_width`；
- DP + MLP-gather 时取各 DP rank 请求数最大值作为 `cuda_graph_bs`，否则取 `forward_batch.batch_size`；
- 默认：`cuda_graph_bs <= self.max_bs`；开启 `--disable-cuda-graph-padding`：`backend.can_run(forward_batch, graph_key)`（要求精确 shape key 已捕获）；
- `require_mlp_sync` 时还要求 `forward_batch.can_run_dp_cuda_graph`（各 rank 都能跑才一起跑）；
- encoder_lens、TBO、ngram 等额外限制。

### 5.2 Decode replay 步骤

`DecodeCudaGraphRunner.execute`（`decode_cuda_graph_runner.py:1299-1345`）：

```python
with timer_ctx, self.backend.replay_session():
    self.load_batch(forward_batch, pp_proxy_tensors)
    ...
    output = self.backend.replay(self._replay_graph_key, forward_batch)
```

展开：

1. **`load_batch`（`1152-1297`）——把 live batch 拷进静态 buffer**
   - 决定 `bs = _pad_to_bucket(raw_bs, self.capture_bs)`（DP/gather 时用 `_max_dp_batch_size`）；
   - `buffer_registry.fill_from(...)`：
     - Phase 1 按每个 slot 的 padding policy 重置 `[raw_n:padded_n]` 尾部（`seq_lens` 填 sentinel，positions/indices/intermediate 清零等，避免沿用上一步残留）；
     - Phase 2 用 `foreach_copy_` 把 live batch 的 tensor 拷进静态 buffer 的 `[:raw_n]`；
     - Phase 3 执行 post_fill（派生量）；
   - TBO 时 `tbo_plugin.replay_prepare(...)`；
   - `build_replay_fb_view(...)` 构造 `batch_size=padded_bs` 的视图，包括 `seq_lens_sum = raw + num_padding * seq_len_fill_value`；
   - **`attn_backend.init_forward_metadata_out_graph(fb_view)`**：在图上外更新 attention 的静态 metadata（KV indices、page table、seq_lens 等），使被捕获的 kernel 读到新数据；
   - 记录 `raw_bs`、`raw_num_token`、`bs`，确定 `shape_key`（bucket、stream、LoRA variant）。

2. **`backend.replay`**：`FullCudaGraphBackend.replay` 只做一件事：

   ```python
   self._graphs[shape_key].replay()
   return self._outputs[shape_key]
   ```

3. **输出切片**：`output.next_token_logits[: self.raw_num_token]`、`hidden_states[:raw_num_token]`；PP 时 `PPProxyTensors` 按 `self.bs` 切。

4. **Breakable replay**：`self._graphs[shape_key].replay()` 分段执行；`replay_session` 中打开 `enable_breakable_cuda_graph()`，让被 `eager_on_graph` 标记的 attention/mamba 层在断点处执行 Python 逻辑。

### 5.3 Prefill replay 步骤

`PrefillCudaGraphRunner.execute`（`prefill_cuda_graph_runner.py:1747-1784`）：

1. 校验 `capture_hidden_mode`；
2. `backend.replay_session()` 下 `load_batch` 拷贝 live prefill batch 到静态 buffer，`shape_key` 由 token bucket（`num_tokens`）加可能的 chunked-prefix variant 决定；
3. chunked prefix 变体时 `_prepare_chunked_prefix_replay` 做前缀 gather；
4. 发布 WAR read-done event；
5. 三条路径：
   - CP BCG：`execute_prefill_cp_bcg`；
   - breakable/full body + eager tail：`_execute_body_capture`（body 走 graph，LM head/logits 在 Python 里 eager 执行）；
   - `tc_piecewise`：`_execute_tc_piecewise`；
6. `_finalize_execute_output` 处理输出切片。

---

## 6. 收益点与代价汇总

### 6.1 收益点

| 收益 | 说明 |
|---|---|
| 降低 CPU launch 开销 | 上百个 kernel launch 合成一次 `cudaGraphLaunch`，decode 尤其明显 |
| 减少 GPU 气泡 | GPU 按图内依赖连续执行，不等 CPU 逐个提交 |
| 降低 Python 开销 | replay 不执行模型 Python 前向，仅保留 metadata/拷贝；CPU 可提前做下一步调度（overlap） |
| 稳定地址 / 私有内存池 | 静态 buffer 地址固定，replay 无 allocator 分配；prefill/decode 共享 pool |
| 延迟与吞吐提升 | 本机实测 decode 走 graph vs eager：吞吐 +76%，TPOT −51% |
| 与 torch.compile 协同 | `tc_piecewise` / `compile_bs` 对捕获区间启用编译 |

### 6.2 代价

| 代价 | 说明 |
|---|---|
| **显存** | 每个 bucket（× LoRA variant × prefill prefix chunk 变体）持有静态输入/输出 buffer 和图私有内存池；模型越大、max_bs 越大、bucket/变体越多越明显。本机小模型 `max_bs=8→16` 只涨 0.02GB，但多层 MoE / EP / 大 max_bs 可能到 GB 级，直接挤占 KV cache / mamba cache，可能反过来降低最大并发 |
| **启动时间** | 每个 bucket 都要 2 次 warmup + 1 次 capture（完整 prefill/decode 前向），bucket 多、模型大、DeepEP、多 LoRA 时启动显著变慢；`--disable-cuda-graph-padding` 会捕获 `1..max_bs` 每个整数，启动和显存最贵 |
| **padding 空转** | bs 非 bucket 时向上 pad 到 bucket，多算 dummy 槽位；prefill 按 token bucket pad，长尾请求可能浪费大量算力；结果正确但浪费 |
| **形状/功能刚性** | 模型代码必须可被 capture（无依赖数据的 Python 分支、动态 shape、外部同步、某些自定义通信）；不满足只能回退 eager。支持动态输入靠 bucket 覆盖 |
| **多 DP rank 耦合** | DP + MLP-sync 下取各 rank 最大请求数选 bucket；**任一 rank 超出能力或不可跑 graph，所有 rank 一起回退 eager** |
| **调试与维护复杂度** | 静态 buffer 必须正确重置 padding；metadata 要拆成 in-graph / out-of-graph；图持有 tensor 地址而非生命周期；Kernel 地址失效、capture 失败等错误更难排查；`--debug-cuda-graph` 是辅助手段 |
| **回退时的沉没成本** | 如果主要负载总是超出 graph 覆盖范围（max_bs 太小）或频繁走不支持的功能，capture 花掉的显存/启动时间没有换来收益 |

---

## 7. 是不是所有时候开 CUDA Graph 都有好处？

**不是。** 分成几类场景看：

### 7.1 Decode：大多数情况值得开

- LLM decode 天然是“小 batch、多步、小 kernel”，launch 开销占比高，graph 收益最稳定；
- 并发超过 `max_bs` 时会整批回退 eager，此时 graph 不仅没收益还白占显存 → **要把 `--cuda-graph-max-bs-decode` 调到实际并发上限附近**（或限制 `--max-running-requests`）；
- batch 非常大、单 kernel 巨大（例如超大 batch + 大模型）时 GPU 本身已饱和，launch 开销占比下降，收益变小，但通常仍不亏；
- 显存紧张时（小显存卡 / KV cache 受限），增大 `max_bs` 捕获图会吃掉 KV 容量，可能降低可并发请求数，需要实测权衡；
- 大量 LoRA adapter 并发时，每个 variant 都可能被捕获一套图，显存/启动成本按变体数放大。

### 7.2 Prefill：收益小得多，且更容易不值

- prefill 单请求 token 多、GEMM 大，通常 GPU 计算饱和，kernel launch 开销占比低；
- 形状随请求长度/chunk 变化大，token bucket 太粗会 padding 浪费，bucket 太密则启动/显存暴涨；
- SGLang 默认把 prefill backend 设为 `breakable`（分段捕获 + attention metadata 图外重算），就是为了在可控前提下只捕获计算密集的 transformer body，把动态部分留在图外；
- `full` prefill 图目前是实验特性（启动会打 warning）；`tc_piecewise` 依赖 torch.compile 的编译/缓存，首次编译耗时高；
- 如果业务以长 prefill 为主（compute-bound），关掉 prefill graph 通常损失很小，偶尔在特定小模型/小 chunk 上 eager 反而更快。

### 7.3 功能/环境上不适合开的情况

- **捕获失败或回退频繁**：某些 attention backend、模型算子、通信后端不支持 graph capture，或依赖数据相关的控制流；
- **频繁变化的动态形状**：如每步变长 embedding、非 bucket 形状、spec 每请求宽度变化（`replace_embeds`、宽度不匹配等会强制 eager）；
- **调试/精度排查**：`--debug-cuda-graph` 仍走 capture 路径但 eager 执行；彻底排查可 `--disable-cuda-graph`；
- **显存极度受限**：graph 占用的常驻显存可能比省下的 launch 开销更值钱；
- **短生命周期/极短 benchmark**：启动 capture 的固定成本可能远超运行期收益。

### 7.4 实用决策表

| 场景 | 建议 |
|---|---|
| 常规 LLM decode 服务 | 保持默认 `full`，设置 `--cuda-graph-max-bs-decode` 覆盖预期并发（如并发 16 → 设 16，别停留默认 8） |
| decode 并发很大 | 增大 max_bs（显存允许时）；若显存不足，限制 `--max-running-requests` 让并发落在 graph 范围内，避免频繁 eager |
| 请求 bs 多为奇数/非 bucket | 默认 padding 会向上对齐，浪费可控；一般不必 `--disable-cuda-graph-padding`（它会把 bucket 变成每个整数，启动/显存代价大） |
| prefill 为主 | 保持默认 `breakable` 或显式 `--cuda-graph-backend-prefill breakable`；若发现无收益可直接 `--disable-prefill-cuda-graph` 做 A/B |
| 显存紧张（小卡） | 比较 graph 显存占用与 KV/mamba cache 容量；适度调小 max_bs，或只用 decode graph |
| 排查 graph 相关问题 | `--debug-cuda-graph`（breakable）定位可疑 layer；或 `--disable-cuda-graph` 对比 |
| 多 DP 分区 | 注意任一 DP rank 超 bucket 会导致全体该步 eager；按最高负载 rank 估算 max_bs |

---

## 8. 关键 CLI 与环境变量

| 选项 | 作用 |
|---|---|
| `--cuda-graph-backend-decode full\|breakable\|tc_piecewise\|disabled` | decode graph 后端，默认 `full` |
| `--cuda-graph-backend-prefill breakable\|full\|tc_piecewise\|disabled` | prefill graph 后端，CUDA 默认 `breakable` |
| `--cuda-graph-max-bs-decode N` | decode 捕获的最大请求数（决定 batch 覆盖上限） |
| `--cuda-graph-max-bs-prefill N` | prefill 捕获的最大 token 数（注意单位） |
| `--cuda-graph-bs-decode / --cuda-graph-bs-prefill` | 显式指定捕获 bucket 列表 |
| `--cuda-graph-config '<json>'` | 按阶段精细配置（优先级最高） |
| `--disable-cuda-graph` | 两阶段都关（调试/对比） |
| `--disable-decode-cuda-graph` / `--disable-prefill-cuda-graph` | 按阶段关 |
| `--disable-cuda-graph-padding` | 取消 bucket 向上对齐，改为捕获 `1..max_bs` 每个整数；启动/显存开销大，和 torch.compile 不兼容 |
| `--debug-cuda-graph` | breakable 下逐步 eager 执行，debug 用 |
| `--enable-profile-cuda-graph` | 捕获期间 profile |
| `SGLANG_ENABLE_CUDA_GRAPH_DEDUP=1` | 开启 graph exec 去重，多 bucket/多 LoRA variant 时减少 instantiate 开销 |
| `SGLANG_GRAPH_BATCH_CAPTURE=1` | 配合 `--enable-profile-cuda-graph` 按 bucket 输出单独 trace |

---

## 9. 代码索引

| 主题 | 位置 |
|---|---|
| 配置 dataclass / 默认值 / JSON 解析 | `model_executor/cuda_graph_config.py` |
| CUDA graph CLI 参数 | `server_args.py:1828-1910` |
| decode/prefill bucket 生成 | `server_args.py:_generate_decode_cuda_graph_batch_sizes` / `_generate_prefill_cuda_graph_batch_sizes`（`5083-5160`） |
| bucket 对齐过滤 | `model_executor/runner/base_cuda_graph_runner.py:68-103` |
| 对齐尺寸公式 | `utils/common.py:get_cuda_graph_batch_size_alignment`（`3798`） |
| forward 分发（graph vs eager） | `model_executor/model_runner.py:1661-1737` |
| decode runner init / capture / capture_one_shape | `model_executor/runner/decode_cuda_graph_runner.py:194-410, 970-1135` |
| decode `can_run_graph` | `model_executor/runner/decode_cuda_graph_runner.py:583-660` |
| decode `load_batch` / `execute` | `model_executor/runner/decode_cuda_graph_runner.py:1152-1297, 1299-1345` |
| prefill runner 概述 / `execute` | `model_executor/runner/prefill_cuda_graph_runner.py:1-35, 1747-1784` |
| Full backend capture / replay | `model_executor/runner_backend/full_cuda_graph_backend.py:88-151` |
| Breakable backend | `model_executor/runner_backend/breakable_cuda_graph_backend.py` |
| Breakable graph 分段实现 | `model_executor/runner_backend_utils/breakable_cuda_graph/breakable_cuda_graph.py` |
| graph exec 去重 | `model_executor/runner_backend/cuda_graph_dedup_mixin.py` |
| 共享 graph 内存池 | `model_executor/runner_utils/pool.py` |
| 静态缓冲区 padding 策略 | `model_executor/cuda_graph_buffer_registry.py`（`fill_from` 约 `382` 起） |
| 前端 bucket 向上对齐 | `model_executor/runner/base_cuda_graph_runner.py:137 _pad_to_bucket` |

---

## 10. 常见误区 FAQ

**Q1：CUDA Graph 会减少计算量吗？**
不会。它只改变 GPU 工作的提交方式，FLOPs 不变；padding 还会多算 dummy 槽位。

**Q2：capture 时保存的输出 tensor 为什么能一直用？**
`replay()` 返回的是 capture 时绑定的输出 tensor 对象（`FullCudaGraphBackend._outputs`），graph 每次 replay 原地写这块显存；调用方按 `raw_num_token` 切片后应尽快消费/拷贝，不能把旧 step 的输出当新数据留着用。

**Q3：为什么开了 graph 还会变慢？**
常见原因：`max_bs` 太小导致高并发时整批回退 eager（还白占 graph 显存）；bucket 太粗导致 padding 浪费；显存被 graph 占用后 KV cache 变小、并发下降；LoRA variant/bucket 太多导致启动慢。

**Q4：prefill 也需要开 CUDA Graph 吗？**
SGLang 默认开 `breakable`（分段捕获 transformer body，attention metadata 图外更新），因为 prefill 计算密集、动态形状多，收益远小于 decode；纯 compute-bound 长 prefill 场景收益很小，建议实测 A/B，必要时 `--disable-prefill-cuda-graph`。

**Q5：`--disable-cuda-graph-padding` 能消除 padding 浪费吗？**
可以避免 bs 对齐，但会把捕获列表改成 `1..max_bs` 每个整数，启动时间和显存显著增加；且 DP attention 等对齐过滤仍可能丢弃奇数 bucket。通常不建议为了少量奇数请求开启。

**Q6：DP attention 下每个 DP 分区各选各的 graph 吗？**
不是完全独立：bucket 由各 DP rank 请求数的最大值决定；任一 rank 超出 `max_bs` 或 `can_run_dp_cuda_graph=False`，该 step 所有 rank 一起走 eager。
