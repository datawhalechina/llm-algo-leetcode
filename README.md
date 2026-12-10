<h1 align="center">模型之下 | hugging-infra</h1>
<p align="center"><strong>大模型训练、推理与优化原理</strong></p>
<p align="center">模型表现背后，训练怎么发生、推理如何运行、性能为什么受限、显存如何优化。</p>

<p align="center">
  <!-- readme-only --> <a href="https://hugging-infra.datawhale.cc/">在线阅读 / Read Online</a> ·
  <a href="#按-part-学习">按 Part 学习 / Learn by Part</a> ·
  <a href="#按方向学习">按方向学习 / Learn by Topic</a>
</p>


[中文版 (Chinese)](#中文版) | [English Version](#english-version)

---

# 中文版

## 项目简介

「模型之下」讲解大模型如何训练、如何推理，以及计算、显存和通信如何影响性能。教程提供可运行的 Notebook、练习和参考答案，你可以从模型架构、训练、推理或算子问题切入，用实验验证自己的判断。

## 从哪开始

### 按 Part 学习

| Part | 什么时候进入 | 学什么 |
|:---|:---|:---|
| [00 · Python、PyTorch 与实验基础](./00_Prerequisites/intro.md) | 刚开始用 Python 或 PyTorch | 张量、自动求导、训练循环和调试 |
| [01 · 硬件、数学与系统](./01_Hardware_Math_and_Systems/intro.md) | 想弄清 GPU、显存或多卡通信的限制 | 数值精度、GPU 内存层级、访存和通信 |
| [02 · PyTorch 算法实战](./02_PyTorch_Algorithms/intro.md) | 会用 PyTorch，想动手理解大模型 | 用 Notebook 实现模型组件，验证训练、推理和量化机制 |
| [03 · Triton 算子开发](./03_Triton_Kernels/intro.md) | 想自己实现和测量 GPU 算子 | 用 Triton 处理数据布局、算子融合和调优 |
| [04 · CUDA C++ 与系统优化](./04_CUDA_and_System_Optimization/intro.md) | 想深入 CUDA 执行、显存管理或多卡训练 | CUDA 编程、运行时、性能分析和分布式训练系统 |
| [05 · 综合项目与决策收口](./05_Integrated_Projects_and_Decisions/intro.md) | 有具体的模型、服务或性能问题，想做完整实验 | 在固定条件下验证效果、比较方案并作出决策 |

### 按方向学习

按你想解决的问题选一条路线。每条导读会串起相关的 Part 小节、Notebook 和项目，并给出推荐起点。量化、并行、数据工程和部署等方向见[完整专题总览](./topic_discussion/intro.md)。

| 方向 | 什么时候进入 | 学什么 |
|:---|:---|:---|
| [模型架构与训练](./topic_discussion/model_architecture_and_training/intro.md) | 想弄清模型如何产生预测、损失如何变成梯度 | 跟踪解码器的前向计算，核对梯度、参数更新和训练状态 |
| [后训练优化](./topic_discussion/post_training_optimization/intro.md) | 想改善已有模型在目标任务上的表现 | 选择监督、偏好或奖励信号，按需用 LoRA 控制参数更新范围，再做独立评测 |
| [推理优化](./topic_discussion/inference_optimization/intro.md) | 想弄清生成为什么慢、缓存为什么增长或请求为什么排队 | 追踪预填充和逐词元解码，理解 KV Cache 的分配与复用、连续批处理与请求调度 |
| [性能优化](./topic_discussion/performance_optimization/intro.md) | 已观察到延迟、吞吐或显存问题，想确认瓶颈 | 在固定负载下建立基线，从执行轨迹和显存记录定位瓶颈，对改动前后做配对复测 |
| [算子优化](./topic_discussion/operator_optimization/intro.md) | 已定位到某个算子或一段计算，想验证改写收益 | 从布局与访存分析入手，比较图融合和 Triton／CUDA 实现，核对数值正确性和完整调用收益 |

![模型之下学习路线图：Part 00–05、五条跨 Part 路线与三条工程生命线](./docs/public/decorative/tutorial_roadmap_readme.svg)

## 🚀 快速开始

运行 Notebook 前可先看[使用指南](./docs/guide.md)。在本地启动 CPU 练习：

```bash
git clone https://github.com/datawhalechina/hugging-infra.git
cd hugging-infra
python tools/install_environment_profile.py \
  --profile BASE-CPU \
  --env-name llm_algo_cpu
conda activate llm_algo_cpu
jupyter lab
```

GPU、推理服务和多卡实验的安装与预检见[使用指南](./docs/guide.md#3-运行专题实验)。

## 📖 更多资源

- [使用指南](./docs/guide.md)——选择学习入口、运行环境和实验路径
- [贡献指南](./docs/contributing.md)——参与内容、代码与测试贡献
- [维护与发布手册](./docs/maintenance.md)——源码同步、统一验证、迁移与发布

仓库曾用名为 `llm-algo-leetcode`，教程早期中文名为「大模型算法实战教程」。

## 👨‍💻 贡献者名单

| 姓名 | 职责 | 简介 |
| :----| :---- | :---- |
| lynn_jingjing | 项目发起人 | 一个算法工程师 |


## 📄 许可声明

本仓库所有 `.ipynb` 文件中的文字内容（Markdown 单元格、公式、图示说明）采用 CC BY 4.0 协议；代码内容（Code 单元格、可执行实现）采用 Apache-2.0 协议。使用、转载、改编时，请按单元格类型分别遵守对应协议。文字协议见 [`LICENSE`](./LICENSE)，代码协议见 [`LICENSE-CODE`](./LICENSE-CODE)。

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


---

# English Version

## Project introduction

hugging-infra explains how large language models train and serve requests, and how computation, GPU memory, and communication shape performance. Use runnable notebooks, exercises, and solutions to explore a question about model architecture, training, inference, or kernels and test your reasoning with experiments.

## Where to start

### Learn by Part

| Part | When to start here | What to learn |
|:---|:---|:---|
| [00 · Python, PyTorch, and experiment basics](./00_Prerequisites/intro.md) | You're new to Python or PyTorch | Tensors, autograd, training loops, and debugging |
| [01 · Hardware, math, and systems](./01_Hardware_Math_and_Systems/intro.md) | You want to understand GPU, memory, or multi-GPU constraints | Numerical precision, the GPU memory hierarchy, memory access, and communication |
| [02 · PyTorch algorithm practice](./02_PyTorch_Algorithms/intro.md) | You know PyTorch and want hands-on LLM practice | Implement model components and explore training, inference, and quantization in notebooks |
| [03 · Triton kernel development](./03_Triton_Kernels/intro.md) | You want to implement and measure GPU kernels | Data layout, kernel fusion, and tuning in Triton |
| [04 · CUDA C++ and systems optimization](./04_CUDA_and_System_Optimization/intro.md) | You want to study CUDA execution, GPU memory management, or multi-GPU training | CUDA programming, runtime behavior, profiling, and distributed training systems |
| [05 · Integrated projects and decisions](./05_Integrated_Projects_and_Decisions/intro.md) | You have a concrete model, serving, or performance problem to test | Validate results, compare options, and make decisions under fixed conditions |

### Learn by topic

Choose a topic based on the problem you want to solve. Each guide links relevant lessons, notebooks, and projects across Parts 00–05 and recommends a starting point. See the [full topic overview](./topic_discussion/intro.md) for quantization, parallelism, data engineering, deployment, and other topics.

| Topic | When to start here | What to learn |
|:---|:---|:---|
| [Model architecture and training](./topic_discussion/model_architecture_and_training/intro.md) | You want to understand how a model makes predictions and how its loss produces gradients | Trace the decoder's forward pass and check gradients, parameter updates, and training state |
| [Post-training optimization](./topic_discussion/post_training_optimization/intro.md) | You want an existing model to perform better on a target task | Choose supervision, preferences, or rewards as training signals, use LoRA where appropriate to limit parameter updates, and evaluate results independently |
| [Inference optimization](./topic_discussion/inference_optimization/intro.md) | You want to understand slow generation, growing caches, or request queues | Trace prefill and token-by-token decoding, then study KV cache allocation and reuse, continuous batching, and request scheduling |
| [Performance optimization](./topic_discussion/performance_optimization/intro.md) | You have noticed a latency, throughput, or memory problem and want to confirm the bottleneck | Establish a baseline with a fixed workload, diagnose bottlenecks from traces and memory records, and run paired before-and-after benchmarks |
| [Operator optimization](./topic_discussion/operator_optimization/intro.md) | You have identified an operator or computation to optimize and want to measure the benefit | Analyze layout and memory access, compare graph fusion and Triton or CUDA implementations, and verify numerical correctness and gains for the full call |

## 🚀 Quick Start

See the [usage guide](./docs/guide.md) before running notebooks. To start the CPU exercises locally:

```bash
git clone https://github.com/datawhalechina/hugging-infra.git
cd hugging-infra
python tools/install_environment_profile.py \
  --profile BASE-CPU \
  --env-name llm_algo_cpu
conda activate llm_algo_cpu
jupyter lab
```

See the [usage guide](./docs/guide.md#3-运行专题实验) for GPU, serving, and multi-GPU setup and preflight checks.

## 📖 More Resources

- [Usage Guide](./docs/guide.md) — learning entry points, runtime environments, and experiment paths
- [Contribution Guide](./docs/contributing.md) — contributing content, code, and tests
- [Maintenance and Release Manual](./docs/maintenance.md) — source synchronization, verification, migration, and release

The repository was formerly named `llm-algo-leetcode`, and the tutorial's original Chinese title was 「大模型算法实战教程」.

## 👨‍💻 Contributors

| Name | Role | Description |
| :---- | :---- | :---- |
| lynn_jingjing | Project initiator | An algorithm engineer |

*(Feel free to add your name here! )*

## 📄 License

Tutorial text in this repository is licensed under [CC BY 4.0](./LICENSE), and code is licensed under [Apache-2.0](./LICENSE-CODE). `.ipynb` files are mixed-content notebooks, so please follow the corresponding license by cell type.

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
