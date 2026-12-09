<h1 align="center">模型之下 | hugging-infra</h1>
<p align="center"><strong>大模型训练、推理与优化原理</strong></p>
<p align="center">模型表现背后，训练怎么发生、推理如何运行、性能为什么受限、显存如何优化。</p>
<p align="center">曾用名：大模型算法实战教程</p>

<p align="center">
  <!-- readme-only --> <a href="https://hugging-infra.datawhale.cc/">在线阅读 / Read Online</a> ·
  <a href="#从哪开始">从哪开始</a> ·
  <a href="./topic_discussion/intro.md">专题总览 / Topics</a>
</p>


[中文版 (Chinese)](#中文版) | [English Version](#english-version)

---

# 中文版

## 从哪开始

| 你现在的情况 | 第一步 |
|:---|:---|
| 刚开始用 Python 或 PyTorch | 从 [Part 00](./00_Prerequisites/intro.md) 按需补 Python、张量、自动求导和训练循环。 |
| 会用 PyTorch，想动手理解大模型 | 从 [Part 02](./02_PyTorch_Algorithms/intro.md) 跑 Notebook，先选模型、训练或推理相关的一组。 |
| 有编程基础，想理解 GPU、显存或多卡通信 | 从 [Part 01](./01_Hardware_Math_and_Systems/intro.md) 补硬件和系统基础。想实现 GPU 算子，可以接 [Part 03 Triton](./03_Triton_Kernels/intro.md)；想深入 CUDA 或系统优化，可以进 [Part 04](./04_CUDA_and_System_Optimization/intro.md)。 |
| 有一个具体的模型、服务或性能问题，想做完整实验 | 从 [Part 05](./05_Integrated_Projects_and_Decisions/intro.md) 选项目，先核对前置知识、运行环境和验证目标。 |

## 学什么方向

- [模型架构与训练](./topic_discussion/model_architecture_and_training/intro.md)：理解 Transformer 的前向计算、反向传播和参数更新。
- [后训练优化](./topic_discussion/post_training_optimization/intro.md)：学习 SFT、LoRA、偏好对齐与评测。
- [推理优化](./topic_discussion/inference_optimization/intro.md)：理解解码、KV Cache、批处理和服务调度。
- [性能优化](./topic_discussion/performance_optimization/intro.md)：建立测量基线，定位延迟、吞吐和显存瓶颈。
- [算子优化](./topic_discussion/operator_optimization/intro.md)：从算子和访存分析走到 Triton、CUDA 与端到端验证。

量化、并行、数据工程、部署等方向见[完整专题总览](./topic_discussion/intro.md)。运行 Notebook 前可先看[使用指南](./docs/guide.md)。

## 🎯 项目简介

这是一个以 Notebook 为载体的大模型算法与系统教程。教程从 Part 02 的 PyTorch 算法实践出发，按需回补 Part 00 / Part 01 的基础，并进一步延伸到 Part 03 的 Triton 算子开发和 Part 04 的 CUDA 与系统优化。

内容围绕可运行实现、实验验证和专题化学习路线组织，帮助学习者逐步理解模型如何计算、如何训练、如何推理，以及性能问题如何被测量和优化。

### ✨ 项目特点

1. **Notebook-first**：每节围绕可运行代码、题目区、答案区和基础验证展开，适合边学边改。
2. **按目标进入**：既支持从 Part 02 开始建立算法实践，也支持按五条主学习路线或基础、横向、领域专题跳读。
3. **算法到系统贯通**：沿着 `PyTorch → Triton → CUDA` 逐步下探，连接模型实现、算子优化、显存管理、通信与系统性能。
4. **用证据做项目判断**：通过 benchmark、profiling、真实 GPU 和 inference backend 实验，对吞吐、延迟、显存、质量和成本进行比较。

## 🌐 教程总览

Part 00–01 提供编程和系统基础，Part 02 用 PyTorch 验证机制，Part 03–04 深入算子与系统实现，Part 05 用综合项目做交付和决策。可以按编号顺读，也可以从目标专题切入，遇到知识缺口再回查对应的 Part。

![hugging-infra 教程主图：Part 00–05、跨 Part 主路线与按需回补专题](./docs/public/decorative/tutorial_roadmap_hero_v5.svg)


<details>
<summary>📚 查看完整资产总览</summary>

![实验金字塔：从基础验证到系统交付](./docs/public/readme/experiment_evidence_pyramid.svg)

这套教程不要求从 `00` 开始按顺序硬读。`00` 主要是前置补齐区，如果你已有基础，可以直接从最相关的部分开始；下面这张表会直接告诉你：每一部分学什么、包含哪些组、适合谁、当前进度如何。

| 部分 | 组别 | 内容定位 | 适合对象 | 状态 |
| ---- | ---- | ---- | ---- | ---- |
| [`第零部分：Python、PyTorch 与实验基础（5 组 / 20 节，已完成，持续优化）`](./00_Prerequisites/intro.md) | [`0A Python 基础与数据表示（4 节）`](./00_Prerequisites/0A.md) / [`0B PyTorch 张量与自动求导（4 节）`](./00_Prerequisites/0B.md) / [`0C PyTorch 模型与训练生命周期（4 节）`](./00_Prerequisites/0C.md) / [`0D Transformer Block 与模型组件（4 节）`](./00_Prerequisites/0D.md) / [`0E 运行诊断与实验基础（4 节）`](./00_Prerequisites/0E.md) | 把 Python、NumPy、PyTorch、训练循环、调试工具和性能意识搭好。 | 第一次进入教程、需要补齐入门前置的人。 | ✅ 已完成，持续优化 |
| [`第一部分：硬件、数学与系统（6 组 / 34 节，已完成，持续优化）`](./01_Hardware_Math_and_Systems/intro.md) | [`1A 数值与规模（4 节）`](./01_Hardware_Math_and_Systems/1A.md) / [`1B 单设备执行、内存与访存（9 节）`](./01_Hardware_Math_and_Systems/1B.md) / [`1C 通信、并行与容错（6 节）`](./01_Hardware_Math_and_Systems/1C.md) / [`1D 执行模型、异步调度与算子映射（7 节）`](./01_Hardware_Math_and_Systems/1D.md) / [`1E 编译与后端（4 节）`](./01_Hardware_Math_and_Systems/1E.md) / [`1F 硬件适配与系统约束（4 节）`](./01_Hardware_Math_and_Systems/1F.md) | 理解硬件、规模、访存、通信、执行与系统约束。 | 想先弄清“为什么要这样写”和“为什么要这样部署”的学习者。 | ✅ 已完成，持续优化 |
| [`第二部分：PyTorch 算法实战（10 组，已完成，持续优化）`](./02_PyTorch_Algorithms/intro.md) | [`2.1 Decoder 组件与注意力`](./02_PyTorch_Algorithms/2_1.md) / [`2.2 模型架构`](./02_PyTorch_Algorithms/2_2.md) / [`2.3 反向传播与训练机制`](./02_PyTorch_Algorithms/2_3.md) / [`2.4 监督微调与参数适配`](./02_PyTorch_Algorithms/2_4.md) / [`2.5 偏好优化与对齐`](./02_PyTorch_Algorithms/2_5.md) / [`2.6 推理执行基础`](./02_PyTorch_Algorithms/2_6.md) / [`2.7 推理策略与服务调度`](./02_PyTorch_Algorithms/2_7.md) / [`2.8 量化与低比特适配`](./02_PyTorch_Algorithms/2_8.md) / [`2.9 通信与并行`](./02_PyTorch_Algorithms/2_9.md) / [`2.10 项目验证与工程收口`](./02_PyTorch_Algorithms/2_10.md) | 在 PyTorch 层把算法、模型、推理、压缩、并行与项目验证先跑通。 | 希望先用熟悉工具建立实现感的人。 | ✅ 已完成，持续优化 |
| [`第三部分：Triton 算子开发（5 组 / 15 节，已完成，持续优化）`](./03_Triton_Kernels/intro.md) | [`3.1 基础篇（5 节）`](./03_Triton_Kernels/intro.md) / [`3.2 过渡篇（2 节）`](./03_Triton_Kernels/intro.md) / [`3.3 进阶A：Attention优化（3 节）`](./03_Triton_Kernels/intro.md) / [`3.4 进阶B：推理优化（2 节）`](./03_Triton_Kernels/intro.md) / [`3.5 项目篇（3 节）`](./03_Triton_Kernels/intro.md) | 把前面学到的算子和优化思路落到 GPU kernel。 | 希望从 PyTorch 走向 Triton 的学习者。 | ✅ 已完成，持续优化 |
| [`第四部分：CUDA C++ 与系统优化（4 组 / 16 节，建设中）`](./04_CUDA_and_System_Optimization/intro.md) | [`4.1 CUDA 编程基础（4 节）`](./04_CUDA_and_System_Optimization/intro.md) / [`4.2 系统级性能优化（4 节）`](./04_CUDA_and_System_Optimization/intro.md) / [`4.3 分布式训练工程（4 节）`](./04_CUDA_and_System_Optimization/intro.md) / [`4.4 架构视野（4 节）`](./04_CUDA_and_System_Optimization/intro.md) | 进一步下探到 CUDA、系统调优和工程化架构。 | 准备做底层性能优化和工程落地的人。 | 🛠 建设中 |
| [`第五部分：综合项目与决策收口`](./05_Integrated_Projects_and_Decisions/intro.md) | 综合项目、架构选型与成本决策 | 汇总多条主线的机制、实验和工程约束。 | 已完成主线学习、准备进行系统收口的人。 | 🛠 建设中 |

</details>

<details>
<summary>🧭 查看完整专题总览</summary>

| 层级 | 入口 | 内容定位 | 适合对象 | 状态 |
| ---- | ---- | ---- | ---- | ---- |
| 主学习路线（建设中） | [`模型架构与训练（Model Architecture and Training）`](./topic_discussion/model_architecture_and_training/intro.md) | 从注意力、位置、专家和记忆结构，进入局部反向、有效更新与状态策略。 | 想把模型结构与训练机制联系起来的学习者。 | 🛠 建设中 |
| 主学习路线（建设中） | [`后训练优化（Post-Training Optimization）`](./topic_discussion/post_training_optimization/intro.md) | SFT / LoRA 基础、偏好数据、DPO、GRPO 与项目交付。 | 想从监督微调继续进入偏好优化与对齐的学习者。 | 🛠 建设中 |
| 主学习路线 | [`推理优化（Inference Optimization）`](./topic_discussion/inference_optimization/intro.md) | FlashAttention、解码、PagedAttention、cache 与 benchmark。 | 想系统理解推理加速路径的学习者。 | ✅ 持续优化 |
| 主学习路线 | [`性能优化（Performance Optimization）`](./topic_discussion/performance_optimization/intro.md) | 包含[测量与诊断方法](./topic_discussion/performance_optimization/methods/intro.md)，从基线、资源约束走到单项与组合决策。 | 想系统定位并优化训练、推理和系统性能的学习者。 | 🛠 建设中 |
| 主学习路线（建设中） | [`算子优化（Operator Optimization）`](./topic_discussion/operator_optimization/intro.md) | 从硬件直觉、图级优化、Triton、经典算子、Attention 到 CUDA 与端到端验证。 | 想从算子实现走向 kernel 和端到端性能优化的学习者。 | 🛠 建设中 |
| 基础支撑专题 | [`模型架构演进（LLM Architecture Evolution）`](./topic_discussion/llm_architecture_evolution/intro.md) | Decoder、注意力、位置、专家与记忆结构比较。 | 想独立研究模型结构的学习者。 | 🛠 建设中 |
| 基础支撑专题 | [`反向传播与训练机制（Backpropagation and Training Mechanics）`](./topic_discussion/backpropagation_training_mechanism/intro.md) | autograd、backward、checkpointing、offload 与训练节奏。 | 想补训练机制底座的学习者。 | ✅ 持续优化 |
| 横切支撑专题 | [`量化与压缩（Quantization and Compression）`](./topic_discussion/quantization_compression/intro.md) | PTQ、QAT、GPTQ、AWQ、FP8 与部署决策。 | 想同时考虑精度、显存、吞吐和部署取舍的学习者。 | ✅ 持续优化 |
| 横切支撑专题 | [`通信与并行（Communication and Parallelism）`](./topic_discussion/communication_parallelism/intro.md) | NCCL、AllReduce、ZeRO、PP、TP 和并行验证。 | 想理解多卡训练和通信边界的学习者。 | ✅ 持续优化 |
| 横切支撑专题（建设中） | [`数据工程（Data Engineering）`](./topic_discussion/data_engineering/intro.md) | 数据生命周期、解析、清洗、去重、配比、合成、血缘与工程化。 | 想同时服务训练、RAG 与数据质量治理的学习者。 | 🛠 建设中 |
| 横切支撑专题（建设中） | [`模型部署与异构执行（Model Deployment and Heterogeneous Execution）`](./topic_discussion/deployment_heterogeneous/intro.md) | 模型产物、推理 backend、CPU/GPU/NPU 协同、资源编排和部署验证。 | 想理解模型如何从文件进入可交付服务的学习者。 | 🛠 建设中 |
| 领域专题（建设中） | [`Agent 基础设施（Agent Infrastructure）`](./topic_discussion/agent/intro.md) | 工具轨迹、沙盒执行、任务调度、可观测性与 Agentic RL。 | 想让模型可靠完成多步工具任务的学习者。 | 🛠 建设中 |
| 领域专题（建设中） | [`多模态与视觉推理（Multimodal and Vision Inference）`](./topic_discussion/multimodal/intro.md) | 以多模态推理为主线，覆盖视觉表示、对齐、视觉 token、推理成本和任务评测；训练作为共享前置。 | 想进入视觉语言模型、文档理解或图文推理的学习者。 | 🛠 建设中 |

</details>

<details>
<summary>🆕 查看更新时间线</summary>

- **2026-10-26**：重整中英文首页导航与 Part 命名，更新教程路线图并以“能力、服务、效率”呈现三条主生命线；用实验金字塔概括从基础验证到端到端项目的证据范围，精简环境入口并同步文档站点首页。
- **2026-09-30**：统一五条主学习路线及基础、横向、领域专题的中英文名称与入口；将显存优化内容正式承接到性能优化，将 SFT / LoRA 与图级编译分别并入后训练优化和算子优化；更新 Part 05 收口定位、专题资产与首页结构图。
- **2026-09-11**：完成当时主路线与横向专题的阶段性梳理，补充 Task0–6 学习入口与项目分工；统一项目节的类型、环境和证据边界，并完成源文件到 `docs/` 的镜像同步与 VitePress 构建验证。Part 02 的 60–76 项目进入持续优化和 GPU 数据采集准备阶段。
- **2026-08-22**：完成 README 首页导航、项目简介与项目特点重写；收口横向专题的五层 Infra 结构与跨专题边界；完成 66、73、75、76 等真实 backend / GPU 项目的结果保存、环境说明和基础验证，并同步文档入口与链接检查。
- **2026-08-17**：统一 Part 01 导读与组页口径，收紧横向专题结构和学习路线表达，补充 Part 02 项目页与图解资产审计，并明确统一验证入口。
- **2026-07-10**：整理首页教程总览与状态列，校正 Part 00 / Part 01 的组名、节数和导航状态。
- **2026-06-26**：重构首页教程总览、状态列和学习路径，明确 Part 00-04、横向专题与共学记录的关系。
- **2026-06-15**：推进第零部分 / 第一部分的分组与导读收口，统一部分级导航，并完成网页底部评论区接入 GitHub Discussions，同时持续扩展第一部分的正文、桥接页与 Notebook 结构。
- **2026-06-13**：修复 dead link，并为未完成页面补充占位页，避免学习入口出现 404。
- **2026-04-21**：更新 Colab 徽章链接，统一指向官方 `datawhalechina` 仓库。
- **2026-04-20**：上线站点首页与部分导学；新增第零部分前置知识与第一部分练习内容，完善在线阅读入口与学习路径。
- **2026-04-18 ~ 2026-04-19**：集中重构第二部分 / 第三部分内容，优化 Notebook、答案区与算子实现说明。
- **2026-04-02**：完成教程核心 Notebook、文档与测试脚本的初始搭建。

> 路径说明：第三部分现用目录为 `03_Triton_Kernels`；CUDA / 系统优化内容已拆分到第四部分。引用时请使用当前目录路径。

</details>

## 🚀 快速开始

推荐从 [`Part 02`](./02_PyTorch_Algorithms/intro.md) 开始：先通过 PyTorch Notebook 建立算法实现感，再根据知识缺口回补 `Part 00` / `Part 01`，最后进入 `Part 03` / `Part 04` 的 GPU 底层优化，并由 `Part 05` 完成项目与决策收口。也可以直接选择一条主学习路线，再按问题进入基础、横向或领域专题。运行 Notebook 前，请先查看 [使用指南](./docs/guide.md) 和对应小节中的环境说明。

| 想完成的任务 | 默认运行入口 | 开始前查看 |
|:---|:---|:---|
| 阅读或运行 CPU 机制练习 | `BASE-CPU` | [使用指南](./docs/guide.md#base-cpu) |
| 运行单卡训练、量化或 GPU 实验 | CUDA PyTorch + 对应能力 profile | [模型、执行栈与环境资产](./docs/gpu_environment_assets.md) |
| 运行 Serving 或多卡项目 | 独立 backend / distributed 环境，并先执行预检 | [使用指南](./docs/guide.md)与[模型、执行栈与环境资产](./docs/gpu_environment_assets.md) |

本地运行 CPU 练习：

```bash
git clone https://github.com/datawhalechina/hugging-infra.git
cd hugging-infra
python tools/install_environment_profile.py \
  --profile BASE-CPU \
  --env-name llm_algo_cpu
conda activate llm_algo_cpu
jupyter lab
```

CUDA、Serving、多卡、CNB 和云端平台不在 README 复制安装矩阵；请从[使用指南](./docs/guide.md)选择路径，再进入对应专题 Quickstart。精确版本与已验证硬件见[模型、执行栈与环境资产](./docs/gpu_environment_assets.md)。

## 📖 更多资源

- [使用指南](./docs/guide.md)——选择学习入口、运行环境和实验路径
- [贡献指南](./docs/contributing.md)——参与内容、代码与测试贡献
- [维护与发布手册](./docs/maintenance.md)——源码同步、统一验证、迁移与发布

## 👨‍💻 贡献者名单

| 姓名 | 职责 | 简介 |
| :----| :---- | :---- |
| lynn_jingjing | 项目发起人 | 一个算法工程师 |


## 📄 许可声明

本仓库所有 `.ipynb` 文件中的文字内容（Markdown 单元格、公式、图示说明）采用 CC BY 4.0 协议；代码内容（Code 单元格、可执行实现）采用 Apache-2.0 协议。使用、转载、改编时，请按单元格类型分别遵守对应协议。文字协议见 [`LICENSE`](./LICENSE)，代码协议见 [`LICENSE-CODE`](./LICENSE-CODE)。

---

# English Version

## Where to start

| Your background or goal | First step |
|:---|:---|
| New to Python or PyTorch | Use [Part 00](./00_Prerequisites/intro.md) to learn the Python, tensor, autograd, and training-loop basics you need. |
| Comfortable with PyTorch and ready to work through LLM implementations | Pick a model, training, or inference notebook group in [Part 02](./02_PyTorch_Algorithms/intro.md). |
| Programming experience and an interest in GPUs, memory, or distributed execution | Start with [Part 01](./01_Hardware_Math_and_Systems/intro.md). Choose [Part 03](./03_Triton_Kernels/intro.md) for Triton kernels or [Part 04](./04_CUDA_and_System_Optimization/intro.md) for CUDA and systems. |
| A concrete model, serving, or performance problem | Pick an integrated project in [Part 05](./05_Integrated_Projects_and_Decisions/intro.md) and check its prerequisites, environment, and validation goal. |

## What to study

- [Model architecture and training](./topic_discussion/model_architecture_and_training/intro.md) traces forward computation, backpropagation, and parameter updates in Transformers.
- [Post-training optimization](./topic_discussion/post_training_optimization/intro.md) covers SFT, LoRA, preference alignment, and evaluation.
- [Inference optimization](./topic_discussion/inference_optimization/intro.md) covers decoding, KV cache, batching, and serving schedules.
- [Performance optimization](./topic_discussion/performance_optimization/intro.md) covers measurement and diagnosis of latency, throughput, and memory bottlenecks.
- [Operator optimization](./topic_discussion/operator_optimization/intro.md) moves from operator and memory-access analysis to Triton, CUDA, and end-to-end validation.

See the [full topic overview](./topic_discussion/intro.md) for quantization, parallelism, data engineering, deployment, and other topics. Use the [guide](./docs/guide.md) before running notebooks.

## 📄 License Notice

All `.ipynb` files in this repository are mixed-content notebooks: Markdown cells (tutorial text, formulas, and figure captions) are licensed under CC BY 4.0, while Code cells (executable implementations) are licensed under Apache-2.0. Please comply with the corresponding license by cell type when using, redistributing, or adapting this repository. See [`LICENSE`](./LICENSE) for text and [`LICENSE-CODE`](./LICENSE-CODE) for code.

## 🎯 Project Introduction

This is a notebook-based tutorial on LLM algorithms and systems. It starts with PyTorch practice in Part 02, lets learners backfill the prerequisites in Part 00 / Part 01 as needed, and extends to Triton kernel development in Part 03 and CUDA and system optimization in Part 04.

The tutorial is organized around runnable implementations, experimental validation, and topic-based learning paths. It helps learners understand how models compute, train, and serve requests, and how to measure and optimize performance problems.

### ✨ Features

1. **Notebook-first**: Each lesson is organized around runnable code, exercises, answer cells, and basic validation.
2. **Goal-oriented entry**: Start from Part 02 for implementation practice, or follow the architecture, post-training, inference, performance, and operator routes.
3. **From algorithms to systems**: Follow the `PyTorch → Triton → CUDA` path across model implementation, kernel optimization, memory, communication, and system performance.
4. **Evidence-based projects**: Use benchmarks, profiling, real GPU runs, and inference backends to compare throughput, latency, memory, quality, and cost.

## 🌐 Tutorial Overview

Parts 00–01 cover programming and systems foundations, Part 02 uses PyTorch to test core mechanisms, Parts 03–04 cover operator and system implementations, and Part 05 applies them to integrated projects and decisions. Follow the numbered Parts in order or start with a topic and revisit the relevant Part when you need more background.

![hugging-infra tutorial map: Parts 00–05, cross-Part routes, and supporting topics](./docs/public/decorative/tutorial_roadmap_hero_v5.svg)

<details>
<summary>📚 View the complete asset overview</summary>

You do not need to start from `00` in strict order. `00` is the prerequisite lane; if you already have the background, jump directly to the part that matches your goal. The table below summarizes each part, its groups, its audience, and its status.

| Part | Groups | Content Positioning | Suitable For | Status |
| ---- | ---- | ---- | ---- | ---- |
| [Part 00: Prerequisites and Environment Setup (5 groups / 20 lessons)](./00_Prerequisites/intro.md) | [0A Python Basics and Data Representation (4 lessons)](./00_Prerequisites/0A.md) / [0B PyTorch Tensors and Autograd (4 lessons)](./00_Prerequisites/0B.md) / [0C PyTorch Model and Training Lifecycle (4 lessons)](./00_Prerequisites/0C.md) / [0D Transformer Block and Model Components (4 lessons)](./00_Prerequisites/0D.md) / [0E Runtime Diagnostics and Experiment Foundations (4 lessons)](./00_Prerequisites/0E.md) | Prerequisites, engineering basics, and notebook-first practice. | First-time learners who need prerequisite support. | ✅ Complete, continuously refining |
| [Part guide: Hardware, Math, and Systems (6 groups / 34 lessons)](./01_Hardware_Math_and_Systems/intro.md) | [1A Numerics and Scale (4 lessons)](./01_Hardware_Math_and_Systems/1A.md) / [1B Single-Device Execution, Memory and Access (9 lessons)](./01_Hardware_Math_and_Systems/1B.md) / [1C Communication, Parallelism and Fault Tolerance (6 lessons)](./01_Hardware_Math_and_Systems/1C.md) / [1D Execution Models, Asynchrony and Operator Mapping (7 lessons)](./01_Hardware_Math_and_Systems/1D.md) / [1E Compilers and Backends (4 lessons)](./01_Hardware_Math_and_Systems/1E.md) / [1F Hardware Adaptation and System Constraints (4 lessons)](./01_Hardware_Math_and_Systems/1F.md) | Hardware, scale, memory access, communication, execution, and system constraints. | Learners who want to understand why things are written and deployed this way. | ✅ Complete, continuously refining |
| [Part 02: PyTorch Algorithm Practice (10 groups)](./02_PyTorch_Algorithms/intro.md) | [2.1 Decoder Components and Attention](./02_PyTorch_Algorithms/2_1.md) / [2.2 Model Architecture](./02_PyTorch_Algorithms/2_2.md) / [2.3 Backpropagation and Training Mechanics](./02_PyTorch_Algorithms/2_3.md) / [2.4 Supervised Fine-Tuning and Parameter Adaptation](./02_PyTorch_Algorithms/2_4.md) / [2.5 Preference Optimization and Alignment](./02_PyTorch_Algorithms/2_5.md) / [2.6 Inference Execution Fundamentals](./02_PyTorch_Algorithms/2_6.md) / [2.7 Inference Strategies and Serving Scheduling](./02_PyTorch_Algorithms/2_7.md) / [2.8 Quantization and Low-Bit Adaptation](./02_PyTorch_Algorithms/2_8.md) / [2.9 Communication and Parallelism](./02_PyTorch_Algorithms/2_9.md) / [2.10 Project Validation and Engineering Closure](./02_PyTorch_Algorithms/2_10.md) | PyTorch-level practice for algorithms, models, inference, compression, parallelism, and project validation. | Learners who want to build implementation intuition with familiar tools. | ✅ Complete, continuously refining |
| [Part 03: Triton Kernel Development (5 groups / 15 lessons)](./03_Triton_Kernels/intro.md) | [3.1 Foundations (5 lessons)](./03_Triton_Kernels/intro.md) / [3.2 Transition (2 lessons)](./03_Triton_Kernels/intro.md) / [3.3 Advanced A: Attention Optimization (3 lessons)](./03_Triton_Kernels/intro.md) / [3.4 Advanced B: Inference Optimization (2 lessons)](./03_Triton_Kernels/intro.md) / [3.5 Projects (3 lessons)](./03_Triton_Kernels/intro.md) | Triton kernel development. | Learners who want to move from PyTorch to Triton. | ✅ Complete, continuously refining |
| [Part 04: CUDA C++ and System Optimization (4 groups / 16 lessons)](./04_CUDA_and_System_Optimization/intro.md) | [4.1 CUDA Programming Basics (4 lessons)](./04_CUDA_and_System_Optimization/intro.md) / [4.2 System-Level Performance Optimization (4 lessons)](./04_CUDA_and_System_Optimization/intro.md) / [4.3 Distributed Training Engineering (4 lessons)](./04_CUDA_and_System_Optimization/intro.md) / [4.4 Architecture Perspective (4 lessons)](./04_CUDA_and_System_Optimization/intro.md) | CUDA C++ and system optimization. | Learners preparing for low-level performance optimization and engineering deployment. | 🛠 In progress |
| [Part 05: Integrated Projects and Architecture Decisions](./05_Integrated_Projects_and_Decisions/intro.md) | Integrated projects, architecture selection, and cost decisions | Consolidates mechanisms, experiments, and engineering constraints across the main routes. | Learners ready to close the loop with system-level decisions. | 🛠 In progress |

</details>

<details>
<summary>🧭 View the complete topic overview</summary>

| Layer | Entry | Content Positioning | Suitable For | Status |
| ---- | ---- | ---- | ---- | ---- |
| Main Study Path (In Progress) | [Model Architecture and Training Topic](./topic_discussion/model_architecture_and_training/intro.md) | Attention, position, experts, memory, local backward, effective updates, and training-state strategies. | Learners who want to connect model structure with training mechanics. | 🛠 In progress |
| Main Study Path (In Progress) | [Post-Training Optimization Topic](./topic_discussion/post_training_optimization/intro.md) | SFT / LoRA foundations, preference data, DPO, GRPO, and project delivery. | Learners who want to continue from supervised fine-tuning into alignment. | 🛠 In progress |
| Main Study Path | [Inference Optimization Topic](./topic_discussion/inference_optimization/intro.md) | FlashAttention, decoding, PagedAttention, cache, and benchmark. | Learners who want practical inference acceleration. | ✅ Ongoing |
| Main Study Path | [Performance Optimization Topic](./topic_discussion/performance_optimization/intro.md) | [Measurement and diagnosis methods](./topic_discussion/performance_optimization/methods/intro.md), memory management, communication costs, and end-to-end decisions. | Learners who want to diagnose and optimize training, inference, and system performance. | 🛠 In progress |
| Main Study Path (In Progress) | [Operator Optimization Topic](./topic_discussion/operator_optimization/intro.md) | Graph rewrites, fusion, Triton, CUDA, memory access, autotuning, and kernel-to-end-to-end validation. | Learners who want to move from operator implementation to kernel and end-to-end optimization. | 🛠 In progress |
| Foundation Topic | [LLM Architecture Evolution Topic](./topic_discussion/llm_architecture_evolution/intro.md) | Decoder, attention, position, experts, and memory structures. | Learners who want to study model architecture independently. | 🛠 In progress |
| Foundation Topic | [Backpropagation and Training Mechanics Topic](./topic_discussion/backpropagation_training_mechanism/intro.md) | Autograd, backward, checkpointing, offload, and training rhythm. | Learners who want stronger training-mechanism foundations. | ✅ Ongoing |
| Cross-Cutting Topic | [Quantization and Compression Topic](./topic_discussion/quantization_compression/intro.md) | PTQ, QAT, GPTQ, AWQ, FP8, and deployment decisions. | Learners balancing accuracy, memory, throughput, and deployment cost. | ✅ Ongoing |
| Cross-Cutting Topic | [Communication and Parallelism Topic](./topic_discussion/communication_parallelism/intro.md) | NCCL, AllReduce, ZeRO, PP, TP, and validation. | Learners who want to understand multi-GPU scaling and communication cost. | ✅ Ongoing |
| Cross-Cutting Topic (In Progress) | [Data Engineering Topic](./topic_discussion/data_engineering/intro.md) | Data lifecycle, parsing, cleaning, deduplication, mixtures, synthesis, lineage, and production pipelines. | Learners building reliable data paths for training, RAG, and evaluation. | 🛠 In progress |
| Cross-Cutting Topic (In Progress) | [Model Deployment and Heterogeneous Execution Topic](./topic_discussion/deployment_heterogeneous/intro.md) | Model artifacts, inference backends, CPU/GPU/NPU coordination, resource orchestration, and deployment validation. | Learners who want to understand how models become deployable services. | 🛠 In progress |
| Domain Topic (In Progress) | [Agent Infrastructure Topic](./topic_discussion/agent/intro.md) | Tool trajectories, sandboxed execution, task scheduling, observability, and agentic RL. | Learners building reliable multi-step tool-using systems. | 🛠 In progress |
| Domain Topic (In Progress) | [Multimodal and Vision Inference Topic](./topic_discussion/multimodal/intro.md) | Multimodal inference as the main line: visual representations, alignment, visual tokens, inference cost, and task evaluation; training is shared prerequisite. | Learners entering vision-language models, document understanding, or multimodal reasoning. | 🛠 In progress |

</details>

<details>
<summary>🆕 View update timeline</summary>

- **2026-10-26**: Refined the bilingual homepage navigation and Part names; updated the tutorial map with the three cross-cutting lifelines—capability, service, and efficiency; replaced the asset map with an experiment pyramid spanning foundational checks to end-to-end projects; and simplified environment entry points while syncing the docs homepage.
- **2026-09-30**: Unified the Chinese and English names and entry points for the five main routes plus foundation, cross-cutting, and domain topics; moved the former memory-optimization route into Performance Optimization, merged SFT / LoRA and graph compilation into Post-Training Optimization and Operator Optimization, and refreshed Part 05 positioning, topic assets, and the homepage structure map.
- **2026-09-11**: Consolidated the main routes and cross-cutting topics available at that stage; added Task 0–6 entry points and project roles; unified project types, environments, and evidence boundaries; and completed source-to-`docs/` mirroring plus VitePress build validation. Part 02 projects 60–76 then entered continued refinement and GPU-data preparation.
- **2026-08-22**: Revised the README navigation, project introduction, and project features; finalized the five-layer Infra structure and cross-topic boundaries; completed result saving, environment notes, and baseline validation for real backend / GPU projects including 66, 73, 75, and 76, together with documentation and link checks.
- **2026-08-17**: Unified the Part 01 guides and group-page conventions, tightened the cross-topic structure and learning paths, reviewed Part 02 project pages and visual assets, and clarified the shared validation entry points.
- **2026-07-10**: Refined the homepage tutorial overview and status columns, aligning the Part 00 / Part 01 group names, lesson counts, and navigation status.
- **2026-06-26**: Reworked the homepage overview, status columns, and learning paths to clarify the relationship between Parts 00-04, cross-cutting topics, and collaborative study.
- **2026-06-15**: Finalized the Part 0 / 1 grouping and guide cleanup, unified the part-level navigation, connected the page comments to GitHub Discussions, and continued expanding Part 1 content, bridge pages, and notebook structure.
- **2026-06-13**: Fixed dead links and added placeholder pages for unfinished content to prevent 404s in learning entry points.
- **2026-04-21**: Updated Colab badges to point to the official `datawhalechina` repository.
- **2026-04-20**: Launched the site homepage and part guides; added Part 0 prerequisites and Part 1 practice content to unify the learning path.
- **2026-04-18 ~ 2026-04-19**: Refactored Part 2 / 3 content, polishing notebooks, answer sections, and operator implementation notes.
- **2026-04-02**: Completed the initial tutorial notebooks, docs, and test scripts.

> Path note: Part 03 now uses `03_Triton_Kernels`; CUDA / system optimization content has moved to Part 04. Use the current directory paths when linking to these pages.

</details>

## 🚀 Quick Start

We recommend starting with [`Part 02`](./02_PyTorch_Algorithms/intro.md) to build implementation intuition, then backfilling `Part 00` / `Part 01` as needed before moving to `Part 03` / `Part 04`. You can also enter through one of the five main routes or a foundation, cross-cutting, or domain topic.

| Goal | Default runtime entry | Read first |
|:---|:---|:---|
| Read or run CPU mechanism exercises | `BASE-CPU` | [Usage guide](./docs/guide.md#base-cpu) |
| Run single-GPU training, quantization, or GPU experiments | CUDA PyTorch + the required capability profile | [Model, execution stack, and environment assets](./docs/gpu_environment_assets.md) |
| Run Serving or multi-GPU projects | An isolated backend / distributed environment with preflight checks | [Usage guide](./docs/guide.md) and [runtime assets](./docs/gpu_environment_assets.md) |

To run CPU exercises locally:

```bash
git clone https://github.com/datawhalechina/hugging-infra.git
cd hugging-infra
python tools/install_environment_profile.py \
  --profile BASE-CPU \
  --env-name llm_algo_cpu
conda activate llm_algo_cpu
jupyter lab
```

CUDA, Serving, multi-GPU, CNB, and cloud setup are kept out of the README. Choose the path in the [usage guide](./docs/guide.md), then follow the relevant topic Quickstart. Exact versions and verified hardware snapshots live in the [environment assets](./docs/gpu_environment_assets.md).

## 📖 More Resources

- [Usage Guide](./docs/guide.md) — learning entry points, runtime environments, and experiment paths
- [Contribution Guide](./docs/contributing.md) — contributing content, code, and tests
- [Maintenance and Release Manual](./docs/maintenance.md) — source synchronization, verification, migration, and release

## 👨‍💻 Contributors

| Name | Role | Description |
| :---- | :---- | :---- |
| lynn_jingjing | Project initiator | An algorithm engineer |

*(Feel free to add your name here! )*

## 📄 License

Tutorial text in this repository is licensed under [CC BY 4.0](./LICENSE), and code is licensed under [Apache-2.0](./LICENSE-CODE). `.ipynb` files are mixed-content notebooks, so please follow the corresponding license by cell type.
