# 大模型推理优化入门导读

> 面向准备学习大模型推理优化的同学，预计阅读 15 分钟。本文不要求掌握 CUDA 或推理框架源码，也不展开复杂的数学推导。第一次阅读时，只需要理解每项技术为什么出现、解决什么问题，以及它们之间的关系。

当你将一篇长文交给大语言模型时，可能需要等待几秒才能看到回答的第一个字。而在回答生成过程中，文字有时也会突然停顿。如果同时有上百位用户请求模型，一张 GPU 又该如何为他们提供服务？

如何让模型更快开始回答、更流畅地输出，并且用有限的硬件服务更多用户？这就是大模型推理优化所关注的问题。

## 1. 大模型是如何完成一次推理的？

### 1.1 从 Token 到自回归生成

训练是让模型学习知识和规律，推理则是使用已经训练好的模型完成任务。在模型眼中，文本是一串 **Token（词元）**，一个 Token 可以是一个字、一个词，也可以是词的一部分。Tokenizer（分词器）负责将文本转换为模型可以处理的 Token ID。

以“中国的首都是”为例，模型先预测“北京”，再根据新的上下文预测“。”，如此往复，直到生成结束。这种依赖已经生成的内容预测下一个 Token 的方式，称为**自回归生成（Autoregressive Generation）**。

假设输入为 x，输出为 y₁、……、y<sub>M</sub>，整段输出的概率可以表示为：

$$
P(y_1,\ldots,y_M\mid x)=\prod_{t=1}^{M}P(y_t\mid x,y_1,\ldots,y_{t-1})
$$

因为下一个 Token 依赖之前的生成结果，普通自回归解码通常需要逐轮执行模型。

### 1.2 Prefill 与 Decode

一次普通的推理请求通常分为两个阶段：

- **Prefill（预填充）**：并行处理已知的输入 Token，计算并保存历史 K/V，得到首个输出 Token 的预测分布。
- **Decode（解码）**：每轮处理上一次生成的 Token，利用历史缓存预测下一个 Token，直到生成结束。

![图1：从输入到自回归生成](assets/history_future/01_request.svg)

两者的瓶颈也往往不同。Prefill 处理大量已知 Token，长输入时计算量和 Attention 读写开销较大；低并发 Decode 每轮只处理少量新 Token，却往往需要读取大量模型权重及历史缓存，容易受显存带宽限制。具体瓶颈还取决于模型、输入长度、批次大小和硬件。

## 2. 如何衡量推理性能？

在学习优化技术前，先弄清楚我们所说的“快”究竟是什么。

![图2：一次请求的性能指标时间线](assets/history_future/02_metrics.svg)

| 指标 | 含义 | 关注的问题 |
| --- | --- | --- |
| TTFT（Time To First Token） | 首 Token 延迟 | 多久开始回答？ |
| ITL（Inter-Token Latency） | 相邻输出 Token 的到达间隔 | 输出是否流畅？ |
| TPOT（Time Per Output Token） | 首 Token 后平均每个 Token 的耗时 | 平均生成速度如何？ |
| E2E Latency | 请求发出到响应结束的完整耗时 | 整个任务多久完成？ |
| Throughput（吞吐量） | 单位时间输出的 Token 数或完成的请求数 | 系统处理能力如何？ |
| GPU Memory | GPU 显存占用 | 能支持多少并发及多长上下文？ |

设请求发出、首 Token 到达、最后一个 Token 到达的时刻分别为 t₀、t₁、t<sub>M</sub>，共输出 M 个 Token（M > 1）：

$$
\mathrm{TTFT}=t_1-t_0,\qquad \mathrm{TPOT}=\frac{t_M-t_1}{M-1}
$$

例如首 Token 等待 200 ms，之后平均每个 Token 耗时 20 ms，生成 101 个 Token 的总耗时约为 2.2 秒（忽略最后的协议收尾时间）。首 Token 后的平均生成速度约为 50 tokens/s。

需要区分**单请求生成速度**和**系统总吞吐量**：服务更多用户可能提高总吞吐量，但不一定让每位用户都更快。在正式实验中，还应关注 P95/P99 延迟、失败率和输出质量。

## 3. 内部 Attention 计算优化：如何让一次模型前向更高效？

### 3.1 Attention 与模型结构优化

Attention（注意力机制）是 Transformer 的核心组件之一。简单来说，Q（Query）表示当前想查找的信息，K（Key）用于匹配，V（Value）提供对应的信息。标准的缩放点积注意力可以表示为：

$$
\operatorname{Attention}(Q,K,V)=\operatorname{softmax}\left(\frac{QK^{\top}}{\sqrt{d_h}}+M_{\mathrm{causal}}\right)V
$$

其中 d<sub>h</sub> 是注意力头维度，M<sub>causal</sub> 是因果掩码，用来限制当前位置只能访问当前和历史位置。

传统多头注意力（MHA）为每个 Query Head 配置独立的 KV Head。后来出现了 MQA（2019）、GQA（2023）和 MLA（2024）等架构，通过共享 KV Head 或压缩 KV 表示，减少历史状态的存储与读取成本。

![图3：MHA、GQA 与 MQA 的 KV 共享方式](assets/history_future/03_attention.svg)

这些是模型架构层面的优化，需要对应的模型权重支持，并不是给任意模型打开一个开关就可以无损实现的。

### 3.2 FlashAttention：三代技术怎样减少开销？

GPU 执行 Attention 时，不仅需要进行矩阵计算，还需要在显存和片上存储之间搬运数据。而数据搬运本身，也会消耗大量时间。

假设输入序列长度为 N，传统 Attention 需要计算一个 N × N 的注意力分数矩阵，并可能将其写入显存，再重新读取以完成 Softmax 和后续计算。随着序列长度增加，中间矩阵越来越大，显存占用和数据搬运成本也随之增加。

FlashAttention 系列正是为了解决这类问题而提出的。

#### FlashAttention-1（2022）：减少数据搬运

[FlashAttention-1](https://arxiv.org/abs/2205.14135) 的核心思想是**分块计算（Tiling）与在线 Softmax（Online Softmax）**。

传统 Attention 需要保存完整的注意力矩阵，而 FlashAttention 将 Q、K、V 划分为多个小块，利用 GPU 内部容量较小但访问速度更快的片上存储，分块完成计算，并不断更新最终结果。

通过在线 Softmax，可以在不保存完整注意力矩阵的情况下，得到与标准 Attention 在数学上等价的计算结果（实际浮点计算可能存在微小误差）。

这样既减少了中间结果的显存占用，也避免了大量不必要的数据搬运。

**核心思想：能在 GPU 内部完成的计算，就尽量不要将中间结果反复写回显存。**

#### FlashAttention-2（2023）：提高计算并行度

FlashAttention-1 减少了数据搬运，但 GPU 的计算资源仍然没有得到充分利用。

[FlashAttention-2](https://arxiv.org/abs/2307.08691) 在第一代的基础上，进一步优化了 GPU 内部的任务分配方式：

- 增加并行计算的机会，让更多计算单元同时工作。
- 优化线程之间的任务划分，减少数据交换和同步开销。
- 减少不必要的非矩阵乘法运算。

如果说第一代是在解决数据搬运过多的问题，那么第二代就是在解决 GPU 内部计算资源利用不充分的问题。

**核心思想：让更多计算单元同时工作，并减少它们之间的协作开销。**

#### FlashAttention-3（2024）：让计算与数据搬运同时进行

即使已经减少了数据搬运，并提高了计算并行度，GPU 仍然可能出现计算单元等待数据、数据搬运单元等待计算完成的情况。

[FlashAttention-3](https://arxiv.org/abs/2407.08608) 进一步利用 Hopper 架构 GPU（如 H100）的硬件特性，通过异步执行和流水线设计，让数据搬运、矩阵乘法和 Softmax 计算尽可能重叠执行。

简单来说，当 GPU 正在计算当前数据块时，可以提前准备后续需要的数据，减少计算过程中的等待时间。

此外，FlashAttention-3 还引入了 FP8 低精度计算路径，在控制数值误差的同时，进一步提升计算效率。

**核心思想：让数据搬运和计算尽可能同时进行，减少 GPU 的空闲等待。**

#### FlashAttention 系列总结

| 版本             | 发布时间 | 核心技术               | 解决的问题               |
| ---------------- | -------- | ---------------------- | ------------------------ |
| FlashAttention-1 | 2022     | 分块计算、在线 Softmax | 数据搬运过多             |
| FlashAttention-2 | 2023     | 并行计算、任务划分     | GPU 计算资源利用不充分   |
| FlashAttention-3 | 2024     | 异步执行、流水线、FP8  | 计算与数据搬运之间的等待 |

从 FlashAttention 的发展过程中，我们可以看到算子优化的三个重要方向：

**减少数据搬运 → 提高计算并行度 → 让计算与数据搬运重叠执行。**

需要注意的是，这三代 FlashAttention 并没有将标准稠密 Attention 的计算复杂度从 O(N²) 降低到 O(N)，而是通过优化数据的存储方式、搬运方式和计算过程，提高实际执行效率。

除了 FlashAttention，推理引擎中还有两种常见的执行优化技术：

- **Kernel Fusion（算子融合）**：将多个计算操作合并到一个 GPU Kernel 中，减少中间结果的显存读写和 Kernel 启动次数。
- **CUDA Graph**：提前记录一系列 GPU 操作，后续直接重复执行，减少 CPU 频繁向 GPU 提交计算任务的开销。

这些技术虽然采用了不同的实现方式，但目标都是一致的：减少不必要的开销，让 GPU 更高效地完成模型计算。

## 4. 缓存与显存优化：已经算过的内容，能否不再算？

### 4.1 KV Cache：复用同一个请求的历史信息

模型生成新的 Token 时，需要访问历史上下文。由于因果注意力的存在，追加新 Token 不会改变已经计算好的历史 K/V。因此可以把它们保存下来，下一轮直接使用，而不必重新计算整个历史序列。

这就是 **KV Cache（键值缓存）**，本质上是以显存空间换取计算时间。历史 Query 不需要缓存，因为未来的 Query 只需要访问历史 K/V。

对于常规 MHA/GQA/MQA，在各层形状一致且不考虑共享、分块预留等开销时，单个请求的 KV Cache 逻辑大小为：

$$
M_{\mathrm{KV}}=2\times L\times H_{\mathrm{KV}}\times d_h\times S\times b
$$

其中 L 为层数，H<sub>KV</sub> 为 KV Head 数，d<sub>h</sub> 为头维度，S 为已缓存 Token 数，b 为每个元素的字节数；系数 2 对应 Key 和 Value。

例如 32 层、8 个 KV Head、头维度 128、BF16 的模型，缓存 8192 个 Token 需要约 1 GiB 显存。8 个相互独立、长度相同的请求就需要约 8 GiB。长上下文与高并发会让缓存成为显存压力的重要来源。

### 4.2 PagedAttention 与 Prefix Cache

KV Cache 解决了历史重算，但还有两个问题：显存如何分配？不同用户是否可以共享已经算过的内容？

- **PagedAttention（2023）**：vLLM 将 KV Cache 分为固定大小的块，按需分配物理显存，通过块表访问。请求不必提前占用一整段最大长度的连续空间。
- **Prefix Cache（前缀缓存）**：若两个请求开头的 Token 序列完全一致，且缓存兼容并仍可用，就可以复用已经计算好的前缀 KV，减少重复 Prefill。
- **RadixAttention（2023—2024）**：SGLang 采用 Radix Tree（压缩前缀树）管理共享前缀，便于查找和复用公共 KV。

![图4：KV Cache、分页管理与跨请求前缀复用](assets/history_future/04_cache.svg)

例如两位用户对同一份合同提出不同问题。如果把系统指令和合同放在前面、不同问题放在后面，第二个请求就有机会复用公共前缀。注意，缓存匹配的是 Token 前缀，而不是语义相近的文字。

**KV Cache 是复用历史，PagedAttention 是管理存储，Prefix Cache 是跨请求复用。** 三者可以组合使用。

## 5. 外部生成优化：能否一次确认多个 Token？

前面的方法主要让模型的每轮计算更高效。另一种思路是减少目标模型需要执行的轮数，这就是**推测解码（Speculative Decoding，也称投机解码）**。

2022 年末提出、2023 年发表的经典方案，引入一个计算成本较低的草稿模型（Draft Model），先预测多个候选 Token，再由原始目标模型（Target Model）一次前向并行核验。

![图5：草稿生成、并行核验与拒绝修正](assets/history_future/05_speculative.svg)

以贪心解码为例，草稿依次提出 A、B、C、D。如果目标模型接受 A、B，在 C 处拒绝并修正为 E，那么 D 依赖错误前缀，也需要被丢弃。本轮最终提交 A、B、E。随机采样还需要正确的接受和修正规则，经典算法可以在数学上保持目标模型的采样分布。

草稿接受率是常用的观察指标：

$$
\mathrm{AcceptanceRate}=\frac{\text{Accepted Draft Tokens}}{\text{Proposed Draft Tokens}}
$$

接受率高并不保证加速：草稿生成和目标核验也有成本。只有节省的目标模型计算时间超过额外开销，才能真正获得收益。

后续研究不断改进草稿的生成方式：

| 代表方法 | 核心思想 |
| --- | --- |
| 独立 Draft Model | 使用较小的语言模型起草 |
| Prompt Lookup | 从已有 Token 序列中寻找重复片段起草 |
| Medusa / EAGLE / MTP（2024） | 利用预测头、目标模型特征或多 Token 预测模块产生候选 |
| EAGLE-3（2025） | 利用目标模型多层特征，并改进多步草稿训练 |
| DFlash / DSpark（2026） | 探索块级并行或半自回归草稿，进一步降低起草开销 |

这些方法的共同目标是用更低成本产生更多能被目标模型接受的候选 Token，而不是取消目标模型的核验。

## 6. 批处理与请求调度：如何让一张 GPU 服务更多用户？

### 6.1 从 Static Batching 到 Continuous Batching

如果每次只为一位用户计算，GPU 资源可能无法充分利用。**Batching（批处理）** 让多个请求一起执行模型，从而提高资源复用和总吞吐量。

假设一个请求每轮 Decode 耗时 20 ms，4 个请求同时执行一轮耗时 25 ms（教学假设）：单用户速度从 50 降至 40 tokens/s，但总吞吐量从 50 提高至 160 tokens/s。

静态批处理需要等待整个批次结束才能开始下一批。2022 年 Orca 提出的迭代级调度，成为 **Continuous Batching（连续批处理）** 的重要基础：每轮结束后，已完成的请求退出，新请求可以在资源允许时加入，减少空闲槽位。

![图6：静态批处理与连续批处理](assets/history_future/06_batching.svg)

### 6.2 Chunked Prefill 与 PD 分离

当 GPU 正在为多个用户 Decode 时，新来的长 Prompt 如果一次性完成 Prefill，可能让其他用户的文字输出暂停。

**Chunked Prefill（分块预填充）** 将长输入拆成多个片段，分轮处理，并尽量让已有 Decode 请求继续推进。这样可以缓解输出停顿，但也可能延长长请求的 TTFT。

更进一步，**PD Disaggregation（Prefill/Decode 分离）** 将两个阶段部署到不同资源池：一组 GPU 处理输入，另一组负责后续生成。它有机会减少阶段干扰，但需要承担 KV Cache 传输、资源调度等额外成本。

## 7. 低精度推理：能否让模型和缓存占用更少显存？

**量化（Quantization）** 是使用更低位宽的数值表示权重、激活或 KV Cache，从而减少存储和数据搬运成本的一类方法。

例如一个 8B 参数的模型，仅计算权重本体：

$$
M_{\mathrm{weight}}=N_{\mathrm{param}}\times\frac{\text{bits}}{8}
$$

![图7：不同精度下的理想权重占用](assets/history_future/07_quantization.svg)

GPTQ、AWQ、SmoothQuant 等方法分别探索如何在低精度下控制误差。常见的 W4A16 表示 4-bit 权重和 16-bit 激活，W8A8 表示两者都是 8-bit。FP8 则是另一种低精度浮点表示。

权重量化与 KV Cache 量化需要区分：前者压缩模型本身，后者压缩随上下文增长的缓存。一个模型即使使用 INT4 权重，KV Cache 也可能仍采用 BF16。实际量化收益还取决于硬件、算子实现、额外元数据以及模型质量，显存降低四倍不代表速度一定提高四倍。

## 8. 现代推理引擎：vLLM、SGLang 等框架在做什么？

Transformers 等工具可以帮助我们加载模型并生成文本。但在线服务还要考虑请求排队、动态组批、缓存管理、算子选择、流式响应等问题。**推理引擎** 将这些优化整合起来，让模型能够高效、稳定地服务大量请求。

| 框架 | 初学者应该了解的特点 |
| --- | --- |
| [vLLM](https://github.com/vllm-project/vllm) | 以 PagedAttention 和高效在线服务著称，整合缓存、批处理、推测解码等技术 |
| [SGLang](https://github.com/sgl-project/sglang) | 以 RadixAttention 和结构化语言模型程序为早期代表，支持高性能推理及缓存复用 |
| [TensorRT-LLM](https://github.com/NVIDIA/TensorRT-LLM) | 面向 NVIDIA GPU 的高性能推理与低精度部署 |
| [llama.cpp](https://github.com/ggml-org/llama.cpp) | 关注本地推理、量化模型及多种硬件环境 |

![图8：现代推理引擎的概念性架构](assets/history_future/08_engine.svg)

以 vLLM 为例，用户请求经过分词后进入队列，调度器决定本轮处理哪些请求，KV Cache Manager 分配或复用缓存，Model Runner 执行模型并完成采样，输出模块将 Token 转换为文字。未完成的请求继续进入下一轮调度。

SGLang 也拥有完整的服务调度和模型执行能力，前缀复用并不是它独有的功能。不同引擎的技术能力大量重叠，不能只凭一个代表性功能判断谁更快；具体选择应结合模型、硬件和真实负载进行测试。

## 9. 总结：如何建立推理优化的整体认知？

| 优化方向 | 代表技术 | 核心思想 | 重点观察 |
| --- | --- | --- | --- |
| 内部计算 | GQA、FlashAttention | 让每轮计算更高效 | TTFT、TPOT、显存 |
| 缓存管理 | KV Cache、PagedAttention、Prefix Cache | 复用结果，合理分配显存 | TTFT、TPOT、缓存占用 |
| 外部生成 | Speculative Decoding、EAGLE-3、DSpark | 减少目标模型串行轮数 | 接受率、TPOT、加速比 |
| 批处理与调度 | Continuous Batching、Chunked Prefill、PD 分离 | 更合理地利用计算资源 | 吞吐量、TTFT、ITL |
| 低精度 | GPTQ、AWQ、FP8、KV 量化 | 减少数据存储和搬运 | 显存、质量、速度 |

后续学习这些技术时，始终带着三个问题：**优化了什么瓶颈？付出了什么代价？如何用实验验证收益？**

比较优化前后的速度，需要固定模型、输入输出工作量、硬件和采样等条件。在输出质量满足要求的前提下，加速比可以表示为：

$$
\mathrm{Speedup}=\frac{T_{\mathrm{baseline}}}{T_{\mathrm{optimized}}}
$$

不要将单项加速比直接相乘，也不要只看接受率或 tokens/s 就认定一种方案更好。

推理优化并不是单纯追求某一个指标最大化，而是在保证任务质量的前提下，减少无效计算和数据搬运，让硬件资源与真实工作负载更好地匹配。

## 延伸阅读

本文是入门导读。对某一方向产生兴趣后，可以进入[推理优化专题](./intro.md)继续学习。以下列出少量代表性论文与官方文档，初次阅读无需全部看完。

| 方向 | 推荐资料 |
| --- | --- |
| Transformer 与 Attention | [Transformer（2017）](https://arxiv.org/abs/1706.03762)、[MQA（2019）](https://arxiv.org/abs/1911.02150)、[GQA（2023）](https://arxiv.org/abs/2305.13245)、[FlashAttention（2022）](https://arxiv.org/abs/2205.14135)、[FlashAttention-2（2023）](https://arxiv.org/abs/2307.08691)、[FlashAttention-3（2024）](https://arxiv.org/abs/2407.08608)、[DeepSeek-V2 / MLA（2024）](https://arxiv.org/abs/2405.04434) |
| 缓存与调度 | [Orca（2022）](https://www.usenix.org/conference/osdi22/presentation/yu)、[PagedAttention（2023）](https://arxiv.org/abs/2309.06180)、[SGLang（2023—2024）](https://arxiv.org/abs/2312.07104)、[Sarathi-Serve（2024）](https://www.usenix.org/conference/osdi24/presentation/agrawal)、[DistServe（2024）](https://www.usenix.org/conference/osdi24/presentation/zhong-yinmin) |
| 推测解码 | [经典 Speculative Decoding（2022—2023）](https://arxiv.org/abs/2211.17192)、[EAGLE-3（2025）](https://arxiv.org/abs/2503.01840)、[DFlash（2026）](https://arxiv.org/abs/2602.06036)、[DSpark（2026）](https://arxiv.org/abs/2607.05147) |
| 低精度推理 | [GPTQ](https://arxiv.org/abs/2210.17323)、[AWQ](https://arxiv.org/abs/2306.00978)、[SmoothQuant](https://arxiv.org/abs/2211.10438) |
| 框架实践 | [vLLM 文档](https://docs.vllm.ai/)、[SGLang 文档](https://docs.sglang.io/) |
