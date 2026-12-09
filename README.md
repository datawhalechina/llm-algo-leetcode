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

「模型之下」是一套以可运行 Notebook 为主的大模型教程。你可以边做练习边对照答案，从 PyTorch 的模型、训练和推理实践深入 Triton、CUDA 与系统优化，再通过 profiling 和 benchmark 验证优化对吞吐、延迟、显存和质量的影响。

本项目原仓库名为 `llm-algo-leetcode`，早期中文名为「大模型算法实战教程」。

## 从哪开始

### 按 Part 学习

Part 00–05 按课程层次组织，从编程和系统基础到综合项目。根据你已有的基础选一个起点。

| 你现在的情况 | 第一步 |
|:---|:---|
| 刚开始用 Python 或 PyTorch | 从 [Part 00](./00_Prerequisites/intro.md) 按需补 Python、张量、自动求导和训练循环。 |
| 会用 PyTorch，想动手理解大模型 | 从 [Part 02](./02_PyTorch_Algorithms/intro.md) 跑 Notebook，先选模型、训练或推理相关的一组。 |
| 有编程基础，想理解 GPU、显存或多卡通信 | 从 [Part 01](./01_Hardware_Math_and_Systems/intro.md) 补硬件和系统基础。想实现 GPU 算子，可以接 [Part 03 Triton](./03_Triton_Kernels/intro.md)；想深入 CUDA 或系统优化，可以进 [Part 04](./04_CUDA_and_System_Optimization/intro.md)。 |
| 有一个具体的模型、服务或性能问题，想做完整实验 | 从 [Part 05](./05_Integrated_Projects_and_Decisions/intro.md) 选项目，先核对前置知识、运行环境和验证目标。 |

### 按方向学习

每条路线的导读会把 Part 00–05 中相关的小节、Notebook 和项目串起来。从导读推荐的小节开始，遇到知识缺口再回到对应的 Part。

- [模型架构与训练](./topic_discussion/model_architecture_and_training/intro.md)：理解 Transformer 的前向计算、反向传播和参数更新。
- [后训练优化](./topic_discussion/post_training_optimization/intro.md)：学习 SFT、LoRA、偏好对齐与评测。
- [推理优化](./topic_discussion/inference_optimization/intro.md)：理解解码、KV Cache、批处理和服务调度。
- [性能优化](./topic_discussion/performance_optimization/intro.md)：建立测量基线，定位延迟、吞吐和显存瓶颈。
- [算子优化](./topic_discussion/operator_optimization/intro.md)：从算子和访存分析走到 Triton、CUDA 与端到端验证。

量化、并行、数据工程、部署等方向见[完整专题总览](./topic_discussion/intro.md)。运行 Notebook 前可先看[使用指南](./docs/guide.md)。

## 🌐 教程总览

| Part | 学什么 |
|:---|:---|
| [00 · Python、PyTorch 与实验基础](./00_Prerequisites/intro.md) | Python、张量、自动求导、训练循环和调试 |
| [01 · 硬件、数学与系统](./01_Hardware_Math_and_Systems/intro.md) | 数值精度、GPU、访存、通信和并行 |
| [02 · PyTorch 算法实战](./02_PyTorch_Algorithms/intro.md) | 用 Notebook 验证模型、训练、推理和量化机制 |
| [03 · Triton 算子开发](./03_Triton_Kernels/intro.md) | 编写 GPU 算子，测量访存与计算效率 |
| [04 · CUDA C++ 与系统优化](./04_CUDA_and_System_Optimization/intro.md) | CUDA 编程、性能分析和分布式系统优化 |
| [05 · 综合项目与决策收口](./05_Integrated_Projects_and_Decisions/intro.md) | 在明确的约束下做端到端验证、比较方案并作出决策 |

![学习路线图：按 Part 或按方向学习，以 KV Cache 的显存增长为跨 Part 示例](./docs/public/decorative/tutorial_roadmap_readme.svg)

## 🚀 快速开始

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

GPU、推理服务和多卡实验的安装与预检见[使用指南](./docs/guide.md#3-运行专题实验)。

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

hugging-infra is a hands-on LLM tutorial built around runnable notebooks with exercises and solutions. It goes from PyTorch model, training, and inference practice to Triton, CUDA, and systems optimization. Use profiling and benchmarks to measure how changes affect throughput, latency, memory use, and model quality.

## Where to start

### Learn by Part

Parts 00–05 progress from programming and systems foundations to integrated projects. Pick a starting point based on what you already know.

| Your background or goal | First step |
|:---|:---|
| New to Python or PyTorch | Use [Part 00](./00_Prerequisites/intro.md) to learn the Python, tensor, autograd, and training-loop basics you need. |
| Comfortable with PyTorch and ready to work through LLM implementations | Pick a model, training, or inference notebook group in [Part 02](./02_PyTorch_Algorithms/intro.md). |
| Programming experience and an interest in GPUs, memory, or distributed execution | Start with [Part 01](./01_Hardware_Math_and_Systems/intro.md). Choose [Part 03](./03_Triton_Kernels/intro.md) for Triton kernels or [Part 04](./04_CUDA_and_System_Optimization/intro.md) for CUDA and systems. |
| A concrete model, serving, or performance problem | Pick an integrated project in [Part 05](./05_Integrated_Projects_and_Decisions/intro.md) and check its prerequisites, environment, and validation goal. |

### Learn by topic

Each topic introduction connects relevant lessons, notebooks, and projects across Parts 00–05. Start with the recommended lesson and revisit the relevant Part when you need more background.

- [Model architecture and training](./topic_discussion/model_architecture_and_training/intro.md) traces forward computation, backpropagation, and parameter updates in Transformers.
- [Post-training optimization](./topic_discussion/post_training_optimization/intro.md) covers SFT, LoRA, preference alignment, and evaluation.
- [Inference optimization](./topic_discussion/inference_optimization/intro.md) covers decoding, KV cache, batching, and serving schedules.
- [Performance optimization](./topic_discussion/performance_optimization/intro.md) covers measurement and diagnosis of latency, throughput, and memory bottlenecks.
- [Operator optimization](./topic_discussion/operator_optimization/intro.md) moves from operator and memory-access analysis to Triton, CUDA, and end-to-end validation.

See the [full topic overview](./topic_discussion/intro.md) for quantization, parallelism, data engineering, deployment, and other topics. Use the [guide](./docs/guide.md) before running notebooks.

## 🌐 Tutorial Overview

| Part | What to learn |
|:---|:---|
| [00 · Python, PyTorch, and experiment basics](./00_Prerequisites/intro.md) | Python, tensors, autograd, training loops, and debugging |
| [01 · Hardware, math, and systems](./01_Hardware_Math_and_Systems/intro.md) | Numerical precision, GPUs, memory access, communication, and parallelism |
| [02 · PyTorch algorithm practice](./02_PyTorch_Algorithms/intro.md) | Explore model, training, inference, and quantization mechanisms in notebooks |
| [03 · Triton kernel development](./03_Triton_Kernels/intro.md) | Write GPU kernels and measure memory and compute efficiency |
| [04 · CUDA C++ and systems optimization](./04_CUDA_and_System_Optimization/intro.md) | CUDA programming, performance analysis, and distributed systems |
| [05 · Integrated projects and decisions](./05_Integrated_Projects_and_Decisions/intro.md) | Validate end to end, compare options, and make project decisions within stated constraints |

## 🚀 Quick Start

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

See the [usage guide](./docs/guide.md#3-运行专题实验) for GPU, serving, and multi-GPU setup and preflight checks.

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
