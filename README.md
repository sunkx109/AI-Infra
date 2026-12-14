# AI-Infra

面向大模型推理系统的源码级学习与实验笔记仓库。内容围绕 **SGLang** 展开，结合源码阅读、benchmark 与 profiler 数据，把“框架调度 → 算子实现 → 性能分析 → 通信并行”串成一条完整的学习路线。


---

## 文档结构

```text
AI-Infra/
├── README.md          # 本文件：总览、目录、roadmap 与写作约定
├── framework/         # 框架层：调度、内存、并行、CUDA Graph、speculative、KV cache 等
├── kernels/           # 算子层：attention / MoE / GEMM / 量化 / norm·rope / sampler（建设中）
├── performance/       # 性能分析：benchmark 口径、profiler、roofline、瓶颈定位与调优（建设中）
└── communication/     # 通信层：TP/DP/EP 集合通信、DeepEP、EPLB、PD 传输、网络与 overlap（建设中）
```

每篇文档统一编号 `NN_topic.md`，在每个目录内按编号递增；跨目录引用使用相对路径。

---

## 现有文档（framework）

| 编号 | 文档 | 回答的问题 |
|---|---|---|
| 01 | [framework/01_scheduler.md](framework/01_scheduler.md) | scheduler 如何组 batch、prefill/decode 谁先谁后、何时排队 |
| 02 | [framework/02_concurrency_and_memory.md](framework/02_concurrency_and_memory.md) | 最大并发由什么决定、显存怎么限制并发 |
| 03 | [framework/03_prefill_decode_timeline.md](framework/03_prefill_decode_timeline.md) | prefill/decode 的顺序、等待、TTFT/ITL 尖峰 |
| 04 | [framework/04_benchmark_metrics.md](framework/04_benchmark_metrics.md) | 每个 benchmark 指标的公式、口径与误读 |
| 05 | [framework/05_cuda_graph_max_bs.md](framework/05_cuda_graph_max_bs.md) | CUDA graph max bs 如何影响凑 batch、padding 与 eager 回退 |
| 06 | [framework/06_max_running_requests_vs_cuda_graph.md](framework/06_max_running_requests_vs_cuda_graph.md) | `--max-running-requests` 与 `--cuda-graph-max-bs-*` 的区别、默认值与配合方式 |
| 07 | [framework/07_parallel_strategy.md](framework/07_parallel_strategy.md) | TP / DP / EP 关系、两种 DP 模式、Hybrid EP+TP、超过 graph max bs 的回退与吞吐扩展结论 |
| 08 | [framework/08_cuda_graph_capture_replay.md](framework/08_cuda_graph_capture_replay.md) | CUDA Graph 的 capture/replay 全流程（代码级）、收益与代价、是否总是值得开 |

建议阅读顺序：01 → 02 → 03 → 04 → 05 → 06 → 08 → 07（先建立单卡视角，再扩展到并行与通信）。

---

## Roadmap

> 说明：按目录分四条线，每条线按 `P0 → P1 → P2` 推进；✅ 已完成，🔲 计划中。后续新增文档直接在此表打勾并补充链接。

### 一、Framework（框架层）

目标：读透 SGLang 一次请求从入口到输出的完整生命周期，以及运行时机制。

| 优先级 | 主题 | 计划文档 | 状态 | 要点 |
|---|---|---|---|---|
| P0 | 调度器与组 batch | `framework/01_scheduler.md` | ✅ | FCFS、prefill 优先、waiting/running、chunked prefill |
| P0 | 并发与显存 | `framework/02_concurrency_and_memory.md` | ✅ | max_running_requests、KV/mamba pool、显存限额 |
| P0 | prefill/decode 时间线 | `framework/03_prefill_decode_timeline.md` | ✅ | TTFT/ITL、排队与交错 |
| P0 | benchmark 指标口径 | `framework/04_benchmark_metrics.md` | ✅ | 吞吐/延迟公式与常见误读 |
| P0 | CUDA Graph max bs | `framework/05_cuda_graph_max_bs.md` | ✅ | bucket 生成、padding、eager 回退 |
| P0 | 最大并发 vs graph max bs | `framework/06_max_running_requests_vs_cuda_graph.md` | ✅ | 准入上限 vs 加速上限 |
| P0 | 并行策略 TP/DP/EP | `framework/07_parallel_strategy.md` | ✅ | 两种 DP、EP=TP、Hybrid EP+TP、吞吐扩展 |
| P0 | CUDA Graph capture/replay | `framework/08_cuda_graph_capture_replay.md` | ✅ | full/breakable/tc_piecewise、收益与代价 |
| P0 | KV Cache 与 Radix Cache | `framework/09_kv_radix_cache.md` | 🔲 | KV pool 分配、radix tree 匹配/淘汰、prefix cache 命中率、hicache |
| P0 | Overlap Scheduler 与 TBO | `framework/10_overlap_scheduler.md` | 🔲 | CPU/GPU overlap、draft/verify 重叠、two-batch-overlap 数据流 |
| P1 | 请求进入服务端的完整链路 | `framework/11_request_lifecycle.md` | 🔲 | tokenizer_manager → scheduler → model_runner → detokenizer，IPC/ZMQ 与流式返回 |
| P1 | Speculative Decoding | `framework/12_speculative_decoding.md` | 🔲 | draft/verify、EAGLE/MTP、接受率、ragged verify、与 graph 的配合 |
| P1 | 内存分池与混合模型 | `framework/13_hybrid_memory_pool.md` | 🔲 | full attention + GDN/Mamba 双池、`--mamba-full-memory-ratio`、chunked mamba cache |
| P1 | LoRA 与多适配器 | `framework/14_lora.md` | 🔲 | LoRA 加载/批处理、graph 多 variant 捕获、性能开销 |
| P2 | PD 分离 | `framework/15_pd_disaggregation.md` | 🔲 | prefill/decode 实例拆分、KV 传输握手、bootstrap room |
| P2 | 模型加载与权重格式 | `framework/16_model_loading.md` | 🔲 | safetensors/GGUF/量化权重加载、TP/EP 切分加载流程 |
| P2 | 运行时配置与 RuntimeContext | `framework/17_runtime_context.md` | 🔲 | ServerArgs 解析、override 管线、RuntimeContext 分层 |

### 二、Kernels / Operators（算子层）

目标：理解每类关键算子在 GPU 上怎么跑、为什么这样切、如何影响端到端性能。

| 优先级 | 主题 | 计划文档 | 状态 | 要点 |
|---|---|---|---|---|
| P0 | Attention Backend 全景 | `kernels/01_attention_backends.md` | 🔲 | FlashInfer / FlashAttention / Triton / DSA、paged KV、metadata 初始化与 graph 兼容 |
| P0 | MoE 计算与路由 | `kernels/02_moe.md` | 🔲 | top-k gating、grouped GEMM、shared experts、FusedMoE 数据流 |
| P0 | GEMM 与量化 | `kernels/03_gemm_quantization.md` | 🔲 | BF16/FP8/MXFP4、CUTLASS/DeepGEMM/Triton、block-wise scale、反量化开销 |
| P1 | Norm / RoPE / Activation | `kernels/04_norm_rope_act.md` | 🔲 | RMSNorm、fused residual、RoPE 变体、SwiGLU 融合 |
| P1 | Sampler 与 Logits 处理 | `kernels/05_sampler.md` | 🔲 | greedy/top-k/top-p、penalty、grammar mask、logprob |
| P1 | GDN / Mamba 线性注意力 | `kernels/06_gdn_mamba.md` | 🔲 | chunked prefill、decode recurrent、state cache 读写 |
| P2 | torch.compile 与 JIT 融合 | `kernels/07_torch_compile_jit.md` | 🔲 | piecewise compile、SGLang JIT kernel、编译缓存与 graph 协同 |
| P2 | 通信算子 | `kernels/08_comm_kernels.md` | 🔲 | all-reduce/all-gather/reduce-scatter、pynccl、NVLS、对称内存 |

### 三、Performance Analysis（性能分析）

目标：建立“指标 → profiler → 瓶颈 → 调参”的闭环方法论，并用实验验证每个优化点。

| 优先级 | 主题 | 计划文档 | 状态 | 要点 |
|---|---|---|---|---|
| P0 | Benchmark 指标与口径 | `framework/04_benchmark_metrics.md` | ✅ | 已归属 framework，性能线直接引用 |
| P0 | Profiling 工具链 | `performance/01_profiling_toolkit.md` | 🔲 | torch profiler、nsys、Chrome trace、kernel 时间线、CPU/GPU 对齐 |
| P0 | 端到端瓶颈定位方法 | `performance/02_bottleneck_analysis.md` | 🔲 | roofline、memory-bound vs compute-bound、launch overhead、气泡分析 |
| P0 | CUDA Graph 调优实测 | `performance/03_cuda_graph_tuning.md` | 🔲 | max_bs/bucket/padding 的吞吐-显存权衡、启动耗时、关闭对比 |
| P1 | 并发与批处理调优 | `performance/04_concurrency_tuning.md` | 🔲 | max_running_requests、chunked_prefill_size、TTFT/ITL/吞吐折中 |
| P1 | 量化性能对比 | `performance/05_quantization_perf.md` | 🔲 | FP8/MXFP4/INT4 吞吐与精度、显存节省、kernel 支持矩阵 |
| P1 | Speculative Decoding 性能 | `performance/06_speculative_perf.md` | 🔲 | draft 接受率、draft/verify 耗时占比、与 graph/overlap 的组合 |
| P2 | Prefix Cache / Radix 命中收益 | `performance/07_prefix_cache_perf.md` | 🔲 | 命中率统计、多轮对话场景、cache 淘汰影响 |
| P2 | 基准测试方法论与回归 | `performance/08_benchmark_methodology.md` | 🔲 | warmup、测量口径、方差控制、自动回归脚本 |

### 四、Communication（通信层）

目标：理清多卡并行时每层通信在做什么、数据量、拓扑与 overlap 方式，能定位通信瓶颈。

| 优先级 | 主题 | 计划文档 | 状态 | 要点 |
|---|---|---|---|---|
| P0 | 并行策略与通信组拓扑 | `framework/07_parallel_strategy.md` | ✅ | TP/DP/EP 关系、组 rank 布局，通信线引用 |
| P0 | TP 通信：all-reduce / all-gather | `communication/01_tp_collectives.md` | 🔲 | attention/MoE 的 TP 通信、pynccl vs NCCL、对称内存/NVLS |
| P0 | EP 通信：DeepEP 与替代后端 | `communication/02_ep_deepep.md` | 🔲 | dispatch/combine、normal vs low_latency、deepep/mooncake/nixl/mori/pplx 对比 |
| P0 | DP Attention 与 MLP Sync | `communication/03_dp_attention_comm.md` | 🔲 | all-gather/reduce-scatter、padding 对齐、DP 间同步与 straggler |
| P1 | EPLB 与专家负载均衡 | `communication/04_eplb.md` | 🔲 | 专家冗余/迁移、统计与调度、与 EP 通信的配合 |
| P1 | 通信-计算 Overlap（TBO/SBO） | `communication/05_overlap_comm_compute.md` | 🔲 | two-batch-overlap、stream/event 编排、DeepEP 异步 |
| P1 | PD 分离 KV 传输 | `communication/06_pd_kv_transfer.md` | 🔲 | prefill→decode KV 传输协议、RDMA/Mooncake、bootstrap room、失败处理 |
| P2 | Elastic EP | `communication/07_elastic_ep.md` | 🔲 | 动态扩缩 EP、rank join、`--max-ep-size`、约束（ep=dp=tp） |
| P2 | 多机与网络拓扑 | `communication/08_multinode_network.md` | 🔲 | 节点内 NVLink / 节点间 IB/RoCE、rank 排布、拓扑调优 |

---

## 近期优先级（Next up）

1. **framework/09 KV Cache 与 Radix Cache**：承接 01/02，补齐内存侧最后一块拼图（KV 池、radix 匹配、淘汰与命中率）
2. **framework/10 Overlap Scheduler 与 TBO**：承接 03，解释 CPU/GPU overlap 与 batch 编排
3. **kernels/01 Attention Backend 全景** + **kernels/02 MoE**：算子线起步，对应现有文档里 profiler 看到的 GEMM/GDN 占比
4. **performance/01 Profiling 工具链** + **performance/03 CUDA Graph 调优实测**：沉淀 05/06/08 的实测方法与调参经验，形成调优手册
5. **communication/01 TP Collectives** + **communication/02 EP DeepEP**：通信线起步，与 07 的拓扑关系衔接

---

## 写作约定

新增文档时遵循以下约定，保证系列可读性和可检索性：

1. **文件名**：`目录/NN_topic.md`，两位数递增编号，新增文档同步更新本 README 的文档表与 roadmap 状态。
2. **文首元信息**（引用块）：
   - 代码版本：对应的上游仓库分支与 commit；
   - 范围：本文覆盖的模块/阶段；
   - 关联文档：前后衔接的文档；
   - `本文回答`：3~5 个具体问题。
3. **正文结构**：
   - 第 1 节先给“一句话结论”表格；
   - 关键机制配 `文件:行号` 引用（注明函数名，方便版本升级后检索）；
   - 有实测数据时注明硬件、模型、启动参数与测量口径；
   - 结尾附“代码索引”表与“常见误区 FAQ”。
4. **实验记录**：benchmark 配置、server/bench 脚本与原始结果放在对应实验目录，文档只引用结论与关键数字。
5. **提交信息**：`docs: <简短说明>`（如 `docs: add CUDA graph capture and replay analysis`），中英文均可但保持统一。

---

## 维护

- 当前 roadmap 是动态清单：完成一篇文档就把对应项标 ✅、补链接，并按“Next up”调整优先级。
- 源码版本变化较大时，在文档文首注明新的 commit，并在“代码索引”中重新核对行号。
