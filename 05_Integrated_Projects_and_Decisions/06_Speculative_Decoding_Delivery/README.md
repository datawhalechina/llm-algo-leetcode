# 推测解码（Speculative Decoding）原理与实验

本实验旨在帮助学习者从理论原理出发，逐步理解推测解码的核心机制，并通过 CPU 模拟实验和真实大模型推理实验，深入理解推测解码如何在保证目标模型输出分布不变的前提下提高推理效率，以及草稿模型、接受率、草稿长度等因素如何影响实际加速效果。

## 一、实验内容

本实验由四个 Notebook 组成，按照「原理与实验导读 → CPU 验证 → Qwen 实测 → Gemma 方案对比」的路线展开。建议按顺序学习，每个 Notebook 均可独立打开和运行，无需依赖前序 Notebook 的运行状态。

| Notebook | 主要学习内容 | 运行资源 |
| --- | --- | --- |
| [01 原理与实验导读](./01_Speculative_Decoding_Theory.ipynb) | 草稿、核验、拒绝修正和加速指标，最后简要介绍各实验 | 无需 GPU，浏览器即可阅读 |
| [02 CPU 模拟实验](./02_CPU_Simulation.ipynb) | 通过 CPU 模拟推测解码过程，从单 Token 采样频率和序列联合概率分布两个角度验证算法的正确性 | CPU |
| [03 Qwen + EAGLE-3 实战](./03_Qwen_EAGLE3.ipynb) | 基于真实模型开展推理实验，对比普通自回归解码与三种 EAGLE-3 配置，并在实验前讲解 EAGLE-3 的特征复用、草稿接受率与加速指标 | 单张 CUDA GPU |
| [04 Gemma 推测解码实战](./04_Gemma_Speculative_Decoding.ipynb) | 解释 Gemma 双模型与 Prompt Lookup 的实验设计，再手写核验并对比三种解码方案 | 单张 CUDA GPU |

## 二、学习目标

完成本实验后，你应该能够：

- 理解传统自回归解码的性能瓶颈，以及推测解码实现加速的基本原理。
- 掌握草稿生成、目标模型并行验证、接受与拒绝修正采样的完整流程。
- 从数学原理和模拟实验两个角度，理解推测解码为什么能够保持目标模型的采样分布。
- 理解草稿长度、接受率、草稿生成开销和目标模型验证开销之间的关系。
- 掌握 EAGLE-3、双模型推测解码和 Prompt Lookup 等不同推测解码方案的基本特点。
- 能够通过实际推理实验分析推测解码的性能收益，并理解为什么推测解码并不总能带来加速。

## 三、实验环境与运行方式

### 1. 一行命令创建环境

已提供 [environment.yml](./environment.yml)，包含四个 Notebook 所需的 Python 依赖，并固定了实测使用的 PyTorch 2.10.0（CUDA 12.8）、vLLM 0.18.0 和 Transformers 4.57.6 等版本。

完整 GPU 环境适用于 **Linux x86_64 + NVIDIA GPU**，需预先安装 Conda，以及支持 CUDA 12.8 的 NVIDIA 驱动。Windows 用户可在支持 GPU 的 WSL2 中运行。只有 CPU 或使用 macOS 时，可按[环境配置说明的 CPU 部分](./ENVIRONMENT.md#cpu)运行前两章。

在终端进入本 README 所在的 `06_Speculative_Decoding_Delivery/` 目录，执行：

```bash
conda env create -f environment.yml
```

该命令会创建名为 `speculative-decoding` 的独立环境并安装依赖。首次安装需要联网下载较大的 CUDA 和 PyTorch 安装包，请等待命令结束。模型权重另行准备，方法见下文。

### 2. 启动 Jupyter 并选择环境

```bash
conda activate speculative-decoding
python -m ipykernel install --user --name speculative-decoding --display-name "Python (Speculative Decoding)"
jupyter lab
```

在 Jupyter 中打开任意一章，选择 **Python (Speculative Decoding)** 内核，然后从第一个代码单元开始运行。如果已经打开了 Jupyter，注册内核后刷新页面并切换到这个内核即可。

可以先在激活环境的终端检查依赖和 GPU：

```bash
python -m pip check
python -c "import torch, transformers, vllm; print('PyTorch:', torch.__version__, 'CUDA:', torch.version.cuda); print('Transformers:', transformers.__version__, 'vLLM:', vllm.__version__); print('GPU available:', torch.cuda.is_available())"
```

`pip check` 应显示 `No broken requirements found.`；GPU 实验还要求 `GPU available: True`。若为 `False`，先检查 GPU 是否分配给当前运行环境及驱动是否可用。

### 3. 准备权重并运行实验

第三章需要 **Qwen3-8B 和配套的 Qwen3-8B-Eagle3**，第四章需要 **Gemma 3 1B IT 和 Gemma 3 270M IT**。两个 Notebook 均提供首次运行的下载辅助函数。按顺序执行，把运行模式设为 `smoke` 或 `full` 后，缺少的权重会自动下载，并显示已完成文件数和单文件下载进度；已有完整本地权重或缓存会直接复用。

第三章默认下载到配置单元中的 `models/` 目录；第四章默认使用 Hugging Face 缓存。Gemma 模型需要先在其页面接受使用条款并取得访问权限，再在终端执行 `hf auth login`。不要把访问令牌粘贴进 Notebook。

模型来源、本地目录写法和显存要求见[环境配置说明](./ENVIRONMENT.md)。按各章配置单元填写 GPU 编号；使用上述统一环境时，第三章的 `VLLM_PYTHON` 保持默认值即可。下载、模型加载、服务初始化和预热均在正式测量前完成，不计入结果表中的生成耗时。

考虑到真实大模型实验涉及模型下载、显存分配和较长的推理时间，GPU Notebook 提供了三种运行模式：

| 运行模式 | 说明 |
| --- | --- |
| `off` | 默认模式，仅用于阅读教程和查看代码，不启动 GPU 实验 |
| `smoke` | 快速验证模式，用于检查模型加载、推理服务及实验流程是否正常 |
| `full` | 完整实验模式，执行正式对照实验并生成性能评测结果 |

建议首次运行时先使用 `smoke` 模式验证环境与实验流程，确认无误后，再切换至 `full` 模式开展完整实验。

对于模型加载、推理预热和批量测试等耗时较长的操作，Notebook 会实时显示当前运行阶段、实验配置及请求完成进度，便于观察实验状态。

第三章设置 `VLLM_MODE`，第四章设置 `GEMMA_MODE`。两个 Notebook 独立运行，各自从头执行。安装完成并不代表显存足够，启动前仍需通过各章的 GPU 预检。

### 4. Windows 上的单张 4090 怎么跑

使用 **WSL2 + Ubuntu**，在 Ubuntu 中创建上述环境并启动 Jupyter。首次 WSL 安装、驱动和显存要求见[环境说明](./ENVIRONMENT.md#windows-与单张-4090)。

- **第三章**：默认 `GPU_PROFILE="auto"` 会为 24GB 卡选中适配配置，也可在配置单元直接写 `GPU_PROFILE="24gb"`。该档使用 512 MiB KV 缓存、1024 Token 上下文和较小的预填充批量，要求至少 **21 GiB 可用显存**。`VLLM_MODE="full"` 仍执行 24 条正式请求。
- **第四章**：保留默认 FP32 与完整扫描配置即可，要求至少 **8 GiB 可用显存**。通过 `GEMMA_MODE="full"` 执行正式对照。
- **WSL2 利用率为 `N/A`**：确认 Windows 上没有其他 GPU 计算任务后，将当前 Notebook 配置单元的 `ALLOW_UNKNOWN_GPU_UTILIZATION` 改为 `True`。显存仍须连续三次满足门槛，缺失利用率与人工确认会写入实验记录。

两章可以共用一张卡顺序运行，第三章会在每档测量后关闭自己的服务。模型、请求、三轮测量和输出质量门槛保持一致，适配配置的性能需用本机数据判断。

## 四、实验结果与性能分析

每次运行都会在 `speculative_lab_results/` 目录下创建独立的实验结果目录，保存以下内容：

- **服务运行日志**：用于观察模型加载、推理服务状态及排查运行异常。
- **JSON 实验记录**：保存逐请求或逐配置的原始实验数据，便于进一步分析。
- **CSV 汇总结果**：汇总不同推理方案的性能指标，便于进行横向对比和可视化分析。

各次实验结果独立保存，避免覆盖历史数据，方便重复实验、参数调整及性能对比。

第三、第四章的速度曲线后附有横纵坐标、各条曲线和结果字段的说明。第三章保留普通续写和代码两类任务的中文指标汇总表，第四章提供本次配置对比表；这些汇总只读取已有数据。

接受率为 0% 也是有效实验结果：有提议且接受数为 0 时保留数据。Qwen 的 EAGLE-3 计数校验仍要求实际核验轮数和提议数均大于 0、接受数字段存在且范围合法。Gemma 的 Prompt Lookup 若没有找到候选，提议数可以为 0，此时接受率记为缺失。

四个 Notebook 已清除历史运行输出。下载本目录即可独立运行，无需克隆仓库或导入仓库工具。实验结果、模型缓存和运行日志不纳入版本管理；运行后请保留自己的原始记录用于复算。

> **学习建议**：本实验的重点不仅是观察推测解码能够带来多少倍的加速，更重要的是理解加速收益从何而来、为什么不同任务的接受率存在差异，以及在什么情况下推测解码可能不升反降。只有理解这些因素之间的关系，才能在真实业务场景中合理选择推理优化方案。
