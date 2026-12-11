# 第五部分：综合项目与决策收口

> 曾用名：综合项目与架构决策。

## 本部分定位

每个项目固定自己的模型、运行负载、硬件和质量门槛，从输入准备测到最终指标，输出可复查的采用、调优或拒绝判断。这里的“端到端”只覆盖项目页声明的实验链，不代表生产上线认证。

<a id="推荐学习方式"></a>

## 5.1 核心交付项目

各项目的输入和运行步骤见项目入口页。

| 项目方向 | 组合范围 | 项目结论 | 环境 |
|:---|:---|:---|:---|
| [推理服务交付综合项目](./01_Inference_Service/index.md) | 推理后端、缓存与并发配置 | 固定请求负载下的质量、服务目标（SLO）、容量与回滚判断 | [`INF-VLLM-011-CU128`](../docs/gpu_environment_assets.md#inf-vllm-011-cu128) |
| [后训练交付综合项目](./02_Post_Training_Delivery/index.md) | MiniMind 数据、SFT、LoRA、DPO 与独立评测 | 固定训练预算下的模型质量、资源与产物交付 | [`PT-SFT-CUDA`](../docs/gpu_environment_assets.md#pt-sft-cuda) |
| [端到端性能优化与回归交付项目](./03_Performance_Optimization_Delivery/index.md) | 优化器路径、激活检查点与组合 | 固定训练负载下的完整训练步收益与回归判断 | [`PERF-CUDA-MECHANISM`](../docs/gpu_environment_assets.md#perf-cuda-mechanism) |
| [量化交付综合项目](./04_Quantization_Delivery/index.md) | GPTQ 产物生成、质量评测与 vLLM 部署 | 量化产物在目标服务负载下的质量、性能与资源结论 | [`Q-CUDA-MECHANISM`](../docs/gpu_environment_assets.md#q-cuda-mechanism) → [`INF-VLLM-011-CU128`](../docs/gpu_environment_assets.md#inf-vllm-011-cu128) |
| [算子优化交付综合项目](./05_Operator_Optimization_Delivery/index.md) | Triton FlashAttention 与两层解码器预填充（prefill） | 固定形状下的输出正确性、长序列延迟与显存结论 | [`PERF-CUDA-MECHANISM`](../docs/gpu_environment_assets.md#perf-cuda-mechanism) |
| [推测解码原理与实验](./06_Speculative_Decoding_Delivery/index.md) | 原理导读、CPU 模拟、Qwen3-8B + EAGLE-3、Gemma 双模型与 Prompt Lookup | 采样正确性、草稿接受率、生成耗时、吞吐与显存；据实选择草稿长度与实现 | [独立实验环境与资源要求](./06_Speculative_Decoding_Delivery/ENVIRONMENT.md) |

## 5.2 开放实践项目

可用于新模型或硬件适配、竞赛任务、行业数据、端侧部署、多模态服务等场景。项目入口和实验记录参见[开放实践项目模板](./open_practice/_template/README.md)。

<a id="综合决策检查表"></a>

## 项目结论依据

- **质量与交付**由留出集、正确性测试、产物校验和回退记录支持。
- **速度与容量**由相同负载下的延迟、吞吐、峰值显存和阶段耗时支持。
- **选型与成本**结合部署拓扑、后端支持和单位请求成本判断。项目结论以实际测过的模型、硬件和负载为准。
