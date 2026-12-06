# 04. Gemma Speculative Decoding | 实验二：Gemma 双模型手写推测解码

> 🚀 **云端运行环境**
>
> 本章节的实战代码可以点击以下链接在免费 GPU 算力平台上直接运行：
>
> [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/datawhalechina/llm-algo-leetcode/blob/main/05_Integrated_Projects_and_Decisions/06_Speculative_Decoding_Delivery/04_Gemma_Speculative_Decoding.ipynb)
> [![Open In Studio](https://img.shields.io/badge/Open%20In-ModelScope-blueviolet?logo=alibabacloud)](https://modelscope.cn/my/mynotebook) *(国内推荐：魔搭社区免费实例)*


本章用 Gemma 3 270M 生成草稿，再由 Gemma 3 1B 核验。我们先手写推测解码，观察草稿如何被接受、猜错后如何修正，再对比普通解码、小模型起草和基于提示词重复片段的起草方法，看看输入长度和草稿长度如何影响接受率与生成速度。

## 4.0 双模型推测解码与 Prompt Lookup 的实验设计

在实验一中，我们使用 vLLM 已经实现好的 EAGLE-3 模块进行推理加速。

这种方式非常接近真实的工业部署场景，但由于推测解码的内部逻辑已经被推理引擎封装，我们很难直接观察草稿是如何生成、核验、拒绝和修正的。

因此，本实验将从另一个角度出发，使用 Gemma 模型手动实现推测解码的核心流程，并对比三种不同的解码方式：

- 普通自回归解码（Autoregressive Decoding）。
- 双模型推测解码（Draft Model Speculative Decoding）。
- 基于文本匹配的推测解码（Prompt Lookup Decoding）。

通过这个实验，我们不仅能够理解推测解码内部究竟发生了什么，还能够认识到：**草稿 Token 并不一定需要由神经网络生成。**

### 4.0.1 普通自回归解码：作为实验基准

首先回顾最传统的自回归解码方式。

假设输入文本为：

```text
The capital of China is
```

目标模型可能依次生成以下 Token（为便于理解，暂时忽略实际分词方式）：

```text
第 1 次前向传播 → Beijing
第 2 次前向传播 → ,
第 3 次前向传播 → which
第 4 次前向传播 → is
```



每次生成新的 Token，都需要依赖前面已经生成的 Token。

即使使用了 KV Cache，模型仍然需要为每个新的 Token 执行一次前向传播。

因此，如果需要生成 100 个 Token，通常需要大约 100 次逐 Token 的预测过程，其中首 Token 可以由 Prefill 阶段产生。

这就是普通自回归解码的主要性能瓶颈之一。

### 4.0.2 方案一：双模型推测解码

为了减少目标模型的前向传播次数，我们引入一个规模更小、运行速度更快的草稿模型。

在本实验中，可以选择两个规模不同且相互兼容的 Gemma 模型：

- Target Model：负责最终的预测和核验。
- Draft Model：负责快速生成候选 Token。

为了简化手写算法，两个模型应使用兼容的 Tokenizer 和 Token ID 映射。

其核心思想是：

**让小模型先生成多个 Token，再让大模型一次性核验，而不是让大模型逐个生成。**

假设当前输入上下文为：

```text
The capital of China is
```

草稿模型连续生成了 4 个候选 Token：

```text
Beijing , which is
```

接下来，目标模型一次性计算这些草稿位置对应的条件概率分布，并按照顺序进行核验。

#### 情况一：全部草稿被接受

```text
草稿模型：Beijing , which is
核验结果：   ✓    ✓   ✓   ✓
```

如果所有草稿均被接受，那么可以直接提交这 4 个 Token。

同时，目标模型还可以根据核验阶段计算出的下一个位置的概率分布，额外生成一个 Token：

```text
最终输出：Beijing , which is located
```

目标模型通过一次批量核验，推进了 5 个 Token。

#### 情况二：部分草稿被拒绝

假设目标模型在第三个位置拒绝了草稿：

```text
草稿模型：Beijing , which is
核验结果：   ✓    ✓   ✗   -
```

前两个 Token 被接受，第三个 Token 被拒绝。

由于第四个 Token 依赖第三个 Token，因此第四个 Token 也必须丢弃。

假设目标模型在第三个位置选择了 `the`，那么最终提交：

```text
最终输出：Beijing , the
```

下一轮解码将从新的上下文继续执行。

这就是推测解码中接受、拒绝和回退机制的基本过程。

### 4.0.3 如何手动实现推测解码？

本实验首先使用贪心解码，以便更加直观地观察核验过程。

整个算法可以拆分为以下五个步骤：

| 步骤 | 输入 | 处理 | 输出 |
|---|---|---|---|
| 1 | 当前 Token 序列 | 草稿模型连续预测多个 Token | 草稿 Token 序列 |
| 2 | 当前序列与草稿序列 | 目标模型执行一次批量前向传播 | 各草稿位置对应的 Logits |
| 3 | 草稿 Token 和目标 Logits | 按顺序比较预测结果 | 连续接受的草稿前缀 |
| 4 | 第一个被拒绝的位置或全部接受的结果 | 生成修正 Token 或 Bonus Token | 本轮最终输出 |
| 5 | 本轮最终输出 | 更新上下文，必要时回退 KV Cache | 下一轮输入序列 |

其核心伪代码如下：

```python
while not finished:

    # 1. 草稿模型生成多个候选 Token
    draft_tokens = draft_model.generate(
        context,
        num_tokens=gamma
    )

    # 2. 目标模型一次性计算候选位置的预测结果
    target_predictions = target_model.verify(
        context,
        draft_tokens
    )

    # 3. 从前往后依次核验草稿
    accepted_tokens = []

    for i in range(len(draft_tokens)):

        if draft_tokens[i] == target_predictions[i]:
            accepted_tokens.append(draft_tokens[i])
        else:
            break

    # 4. 提交已接受的草稿
    context.extend(accepted_tokens)

    # 5. 添加修正 Token 或 Bonus Token
    next_token = target_predictions[len(accepted_tokens)]
    context.append(next_token)
```

上述代码是用于理解算法流程的伪代码，并不是可以直接调用的 Transformers API。

真实实现中，还需要考虑：

- 目标模型 Logits 与草稿 Token 的位置对齐。
- Attention Mask 与 Position IDs 的正确设置。
- KV Cache 的更新与回退。
- EOS Token 和最大生成长度限制。
- 草稿模型与目标模型之间的 Tokenizer 兼容性。
- GPU 计算的同步及准确计时。

特别需要注意，目标模型在位置 $i$ 输出的 Logits 用于预测下一个位置的 Token，不能直接将同一位置的输入 Token 和输出 Logits 进行比较。

此外，如果使用随机采样，而不是贪心解码，则不能简单比较 argmax，需要使用[第一章 §1.4](./01_Speculative_Decoding_Theory.md)介绍的接受概率与修正采样机制。

### 4.0.4 方案二：Prompt Lookup Decoding

传统双模型推测解码和[第三章的 EAGLE-3](./03_Qwen_EAGLE3.md)，都需要通过额外的神经网络模块生成草稿。

那么，有没有一种方法，连草稿模型都不需要？

答案是有的，这就是 Prompt Lookup Decoding。

Prompt Lookup 的核心思想非常简单：

**如果当前需要生成的内容曾经在输入文本或历史 Token 序列中出现过，那么可以直接查找并复制这些内容作为草稿。**

它不需要小语言模型，也不需要额外训练草稿模块。

#### 一个简单的例子

假设当前上下文包含以下内容：

```text
中国的首都是北京，北京是一座历史悠久的城市。

请回答：中国的首都是
```

当前序列的末尾为：

```text
中国的首都是
```

Prompt Lookup 在已有的 Token 序列中进行查找，发现前面曾经出现过相同的内容：

```text
中国的首都是 → 北京，北京是一座历史悠久的城市。
```

因此，可以直接从匹配位置的后面提取若干 Token 作为草稿：

```text
候选草稿：北京，北京是...
```

然后将这些草稿交给目标模型进行核验。

整个过程中，不需要执行额外的草稿模型前向传播。

需要注意，这里只是用自然语言展示匹配过程，实际算法匹配的是 Token ID 序列，而不是直接匹配汉字或字符串。

### 4.0.5 Prompt Lookup 是如何找到草稿的？

Prompt Lookup 通常通过 N-gram 匹配实现。

所谓 N-gram，就是由连续 $N$ 个 Token 组成的序列。

例如，假设我们已经拥有以下 Token 序列：

```text
A B C D E F G A B C
```

当前序列末尾是：

```text
A B C
```

算法首先使用末尾的 3 个 Token，在历史序列中查找相同的连续序列：

```text
历史序列：

[A B C] D E F G A B C

当前末尾：

                [A B C]
```

发现前面的 `A B C` 与当前序列末尾完全一致。

于是，取出历史匹配位置后面的若干 Token：

```text
D E F
```

将其作为当前需要生成的候选草稿。

接下来，由目标模型判断这些 Token 是否可以被接受。

其完整流程如下：

```text
当前 Token 序列
       │
       ▼
提取末尾 N 个 Token
       │
       ▼
在历史 Token 序列中查找相同的 N-gram
       │
       ├── 找到匹配
       │       │
       │       ▼
       │   提取匹配位置之后的 Token
       │       │
       │       ▼
       │   目标模型并行核验
       │       │
       │       ▼
       │   接受或拒绝候选 Token
       │
       └── 未找到有效匹配
               │
               ▼
           普通自回归解码
```

在实际实现中，如果较长的 N-gram 无法找到匹配，可以尝试使用更短的 N-gram。

例如：

```text
优先匹配 4 个 Token
        ↓ 未匹配
尝试匹配 3 个 Token
        ↓ 未匹配
尝试匹配 2 个 Token
        ↓ 未匹配
尝试匹配 1 个 Token
        ↓ 未找到有效候选
回退到普通自回归解码
```

较长的匹配序列通常具有更强的上下文约束，但也更难找到匹配。

较短的匹配序列更容易命中，但生成的草稿可能不够准确。

因此，N-gram 匹配长度同样需要在候选覆盖率和候选质量之间寻找平衡。

### 4.0.6 Prompt Lookup 为什么能够加速？

传统双模型推测解码需要执行以下操作：

```text
小模型生成草稿 → 大模型核验 → 提交 Token
```

Prompt Lookup 则变成：

```text
历史 Token 查找 → 大模型核验 → 提交 Token
```

两者之间最大的区别是草稿的来源。

| 对比维度 | 双模型推测解码 | Prompt Lookup |
|---|---|---|
| 草稿来源 | 小语言模型预测 | 历史 Token 匹配 |
| 是否需要额外模型 | 需要 | 不需要 |
| 是否需要草稿模型权重 | 需要 | 不需要 |
| 草稿生成成本 | 小模型前向传播 | Token 序列查找 |
| 额外显存占用 | 模型权重与 KV Cache | 通常较小 |
| 适用任务 | 通用文本生成 | 输入与输出存在较多重复的任务 |
| 潜在缺点 | 草稿模型存在额外计算开销 | 找不到匹配时难以获得加速 |

由于 Token 查找通常比执行神经网络前向传播更加轻量，因此 Prompt Lookup 可以显著降低草稿生成开销。

但是，它并不是在所有场景下都有效。

如果目标模型需要生成大量从未出现过的新内容，那么历史序列中可能找不到合适的候选 Token，导致系统频繁回退到普通解码。

### 4.0.7 Prompt Lookup 适合哪些任务？

Prompt Lookup 更适合输入内容与输出内容之间存在较多 Token 重叠的场景。

| 任务类型 | 潜在适用程度 | 原因 |
|---|---|---|
| 信息抽取 | 高 | 输出经常直接来自原始输入 |
| 文档内容复述 | 高 | 大量文本可以从原文中匹配 |
| 结构化信息生成 | 较高 | JSON、HTML 等格式可能包含重复结构 |
| 表格内容提取 | 较高 | 字段名称、标签和格式可能反复出现 |
| 代码修改 | 较高 | 修改后的代码可能保留大量原始代码 |
| 文本摘要 | 取决于任务 | 抽取式摘要通常比高度抽象的摘要更容易匹配 |
| 机器翻译 | 取决于任务 | 不同语言之间的 Token 重叠可能较少 |
| 开放式问答 | 较低 | 可能需要生成大量未出现过的内容 |
| 创意写作 | 较低 | 新内容较多，历史匹配的价值有限 |

以上是基于任务特点的理论分析，实际效果仍需通过实验验证。

例如，在文档解析、表格结构化和 HTML 生成场景中，经常需要输出：

```html
<tr>
    <td>...</td>
    <td>...</td>
</tr>
```

其中部分 HTML 标签会重复出现。

当这些重复结构已经出现在模型的历史输出中时，Prompt Lookup 就有机会直接复用它们作为草稿，减少额外预测成本。

但如果模型需要生成大量不同的单元格文本，或者生成的结构变化较大，实际接受率也可能下降。

### 4.0.8 实验设计

本实验使用相同的 Gemma 目标模型，对比三种解码方案：

| 实验组 | 解码方式 | 实验目的 |
|---|---|---|
| Baseline | 普通自回归解码 | 建立目标模型的推理性能基准 |
| Draft Model | 双模型推测解码 | 验证通过小模型生成草稿的加速效果 |
| Prompt Lookup | 基于历史 Token 匹配的推测解码 | 验证不使用额外草稿模型的加速效果 |

为了充分观察不同草稿策略的特点，可以选择以下几类输入任务进行测试：

| 测试任务 | 主要特点 | 观察重点 |
|---|---|---|
| 普通知识问答 | 输出不一定出现在 Prompt 中 | 双模型推测解码的通用加速能力 |
| 文本内容提取 | 输入与输出重叠程度较高 | Prompt Lookup 的加速能力 |
| 文本摘要 | 部分内容可以从原文复用 | 不同草稿策略的适应性 |
| 代码生成与修改 | 存在重复的语法结构 | 候选匹配与接受情况 |
| JSON 或 HTML 生成 | 存在重复标签与固定格式 | 结构化输出中的加速效果 |

各组实验应保持目标模型、硬件、输入 Prompt、采样参数和输出长度限制一致。

为了方便验证输出正确性，建议优先使用贪心解码，即设置 `do_sample=False`。

### 4.0.9 实验结果记录

建议记录以下实验结果：

| 解码方式 | 输出 Token 数量 | 总耗时 | Tokens/s | 接受率 | 平均草稿接受长度 | 加速比 | 输出一致性 |
|---|---:|---:|---:|---:|---:|---:|---|
| Baseline | 待测 | 待测 | 待测 | — | — | 1.00× | 基准 |
| Draft Model | 待测 | 待测 | 待测 | 待测 | 待测 | 待测 | 待验证 |
| Prompt Lookup | 待测 | 待测 | 待测 | 待测 | 待测 | 待测 | 待验证 |

对于 Prompt Lookup，还可以额外记录以下指标：

- **匹配次数**：成功找到历史 N-gram 的次数。
- **草稿命中率**：成功生成候选草稿的轮数占比。
- **回退次数**：由于无法找到有效匹配而使用普通解码的次数。
- **查找耗时**：执行历史 Token 匹配所消耗的时间。

这些指标能够帮助我们进一步理解 Prompt Lookup 的性能瓶颈。

如果使用的推理接口没有暴露草稿接受计数等指标，则需要通过手写核验逻辑或额外的统计代码获取，不能直接根据最终输出长度推算。


> **实验目标**
>
> 通过手动实现推测解码的核心核验过程，理解草稿生成、并行核验、接受与拒绝、Token 修正以及缓存回退等底层机制。
>
> 同时，通过双模型推测解码与 Prompt Lookup 的对照实验，认识到推测解码并不是某一种固定的模型结构，而是一种通用的生成加速思想：先通过低成本的方式产生候选 Token，再由目标模型进行核验。

## 4.1 准备模型和实验环境

本章使用 Gemma 3 系列模型开展推测解码实验，分别选择一个较大的目标模型和一个轻量级的草稿模型。

### 4.1.1 模型选择

| 模型角色 | 模型名称 | 参数量 | 主要作用 |
| --- | --- | --- | --- |
| Target Model（目标模型） | [google/gemma-3-1b-it](https://huggingface.co/google/gemma-3-1b-it) | 1B | 核验草稿 Token，决定最终输出结果 |
| Draft Model（草稿模型） | [google/gemma-3-270m-it](https://huggingface.co/google/gemma-3-270m-it) | 270M | 快速预测后续 Token，为目标模型提供候选序列 |

选择这两个模型的主要原因是：

- 模型参数量较小，普通单卡 GPU 即可完成实验。
- 两个模型属于同一模型系列，便于进行 Tokenizer 和词表兼容性检查。
- 草稿模型的参数量明显小于目标模型，适合用于观察推测解码的实际加速效果。

### 4.1.2 下载模型权重

Gemma 系列模型需要在 Hugging Face 上接受相应的模型使用条款后才能下载。

首先，访问上面的两个模型页面，登录 Hugging Face 账号并接受模型使用条款。

然后，在终端执行以下命令完成身份认证：

```bash
hf auth login
```

根据提示输入 Hugging Face Access Token，即可在后续实验中自动下载模型权重。

注意，不要将 Access Token 直接写入 Notebook，避免在分享代码时泄露个人访问凭证。

如果已经提前下载了模型权重，也可以直接将模型名称修改为本地模型目录，无需重复下载。

### 4.1.3 配置 Python 环境

第三、四章共用本目录的 [environment.yml](./environment.yml)，无需重复安装。首次运行时，在终端进入本目录执行：

```bash
conda env create -f environment.yml
```

然后按 [README](./README.md#2-启动-jupyter-并选择环境) 激活环境并注册 Jupyter 内核。环境文件固定了实测使用的 PyTorch 2.10.0（CUDA 12.8）与 Transformers 4.57.6；本章的接受率统计使用该版本的生成接口，建议先保留这些版本。

下一单元会显示 PyTorch、Transformers 和 CUDA 状态，确认 `CUDA available: True` 后再启用 GPU 实验。

### 4.1.4 为什么本章需要分别关闭和开启 KV Cache？

本章实验分为两个阶段，分别用于理解算法原理和验证实际加速效果。

| 实验阶段 | KV Cache | 主要目的 |
| --- | --- | --- |
| 手写推测解码实验 | 关闭 | 观察完整的 Logits、草稿生成、并行核验、拒绝与修正过程 |
| Transformers 性能对照实验 | 开启 | 在更接近实际推理的条件下，对比不同解码方案的性能 |

在手写推测解码阶段，为了降低代码复杂度，我们暂时不考虑 KV Cache 的更新和回退，而是直接对完整 Token 序列执行前向传播。

这种实现方式虽然会产生额外的重复计算，但能够更加直观地展示推测解码的核心流程。

在第 4.5 节中，我们将使用 Transformers 自带的生成接口，在启用 KV Cache 的条件下，对比以下三种解码方式：

- 普通自回归解码（Baseline）。
- 双模型推测解码（Draft Model）。
- 基于 N-gram 匹配的推测解码（Prompt Lookup）。

因此，手写实验主要用于理解算法，正式对照实验主要用于评估性能。不要直接将关闭 KV Cache 的教学实现作为实际生产环境中的性能依据。

### 4.1.5 在 Windows 上运行

如果使用 Windows 操作系统，建议与第三章保持一致，使用 WSL2 + Ubuntu 搭建实验环境。

本章与第三章共用本目录的 `environment.yml`。

在开始实验之前，请确认：

- WSL2 能够正常访问 NVIDIA GPU。
- PyTorch 能够正常使用 CUDA。
- 当前 GPU 至少具有 8 GiB 可用显存。
- 没有其他占用大量 GPU 资源的计算任务。


推荐运行顺序如下：

```text
完成 Python 环境配置
        ↓
准备目标模型与草稿模型权重
        ↓
检查 CUDA 与 GPU 可用显存
        ↓
运行 smoke 模式，验证实验流程
        ↓
运行 full 模式，执行完整实验
        ↓
查看实验结果与性能对比曲线
```

> **学习建议**
>
> 首次运行时，建议先使用默认配置完成实验，理解草稿生成、并行核验以及接受与拒绝机制。
>
> 在掌握基本流程后，再尝试修改计算精度、草稿长度和输入负载等参数，观察它们对接受率、生成速度和加速比的影响。
## 公共依赖与设备设置

下面的单元准备进度显示、GPU 空闲检查和本次输出目录。可以直接从本文件开始。

```python
#环境检查
import torch
import transformers

print("PyTorch:", torch.__version__)
print("Transformers:", transformers.__version__)
print("CUDA available:", torch.cuda.is_available())

if torch.cuda.is_available():
    print("CUDA version:", torch.version.cuda)
    print("GPU:", torch.cuda.get_device_name(0))

```


```python
import os
import time
import json
import subprocess
from pathlib import Path
from datetime import datetime, timezone
from contextlib import contextmanager

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from IPython.display import display

GPU_INDEX = os.getenv("SPEC_GPU_INDEX", "0")
# 仅在 WSL2 利用率为 N/A，且已确认没有其他 GPU 计算任务时改为 True。
ALLOW_UNKNOWN_GPU_UTILIZATION = os.getenv("SPEC_ALLOW_UNKNOWN_GPU_UTILIZATION", "0") == "1"
run_label = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")
OUT = Path(os.getenv("SPEC_LAB_OUT", str(Path("speculative_lab_results") / run_label)))

@contextmanager
def experiment_progress(title, total, unit):
    """显示当前步骤和已完成步骤；进度条只累计完成的请求或检查。"""
    from html import escape
    from IPython.display import HTML, display

    started = time.monotonic()
    done = 0
    handle = None
    steps = {}

    def update(stage, advance=0, *, step=None, completed=False, fraction=None):
        """用同一个 step 更新状态，completed=True 时保留该步骤的完成标记。"""
        nonlocal handle, done
        done += advance
        if step is not None:
            steps[step] = (stage, completed)
        elapsed = int(time.monotonic() - started)
        label = f"{done}/{total} {unit} · 已用 {elapsed // 60}m {elapsed % 60:02d}s"
        rows = "".join(
            f'<li style="margin:0.3em 0"><span>{"✓" if finished else "…"} </span>'
            f'{escape(message)}</li>'
            for message, finished in steps.values()
        )
        stage_bar = ""
        if fraction is not None:
            value = max(0., min(1., float(fraction)))
            stage_bar = (f'<div>当前步骤：{100 * value:.0f}%</div>'
                         f'<progress value="{value}" max="1" style="width:min(100%,36rem)"></progress>')
        elif not completed and any(word in stage for word in ("加载", "下载")):
            # 后端未提供可计算的总量时显示不定进度，不编造百分比。
            stage_bar = '<div>当前步骤进行中</div><progress style="width:min(100%,36rem)"></progress>'
        view = HTML(
            '<div role="status" style="padding:0.6em 0">'
            f'<strong>{escape(title)}</strong><div>{escape(label)}</div>'
            f'<progress value="{done}" max="{total}" '
            'style="width:min(100%, 36rem)"></progress>'
            f'<div style="margin:0.4em 0">{escape(stage)}</div>{stage_bar}'
            '<div style="max-height:20em;overflow-y:auto">'
            f'<ul style="list-style:none;padding-left:0.3em">{rows}</ul></div></div>'
        )
        if handle is None:
            handle = display(view, display_id=True)
        else:
            handle.update(view)

    update("准备中")
    try:
        yield update
    except KeyboardInterrupt:
        update("实验已中断，已完成的步骤见上方")
        raise
    except Exception:
        update("当前步骤失败，原因见下方报错")
        raise
    else:
        update("所有步骤已完成")




def nvidia_smi_path():
    """找到当前系统的 nvidia-smi，也支持未加入 PATH 的 WSL2 驱动工具。"""
    import shutil
    from pathlib import Path

    executable = shutil.which("nvidia-smi")
    if executable:
        return executable
    wsl_tool = Path("/usr/lib/wsl/lib/nvidia-smi")
    if wsl_tool.is_file():
        return str(wsl_tool)
    raise RuntimeError("找不到 nvidia-smi。Windows 请先配置 WSL2 和支持 CUDA 的 NVIDIA Windows 驱动。")


def nvidia_number(value):
    """把 nvidia-smi 的数值转为数字，N/A 或不支持的字段保留为 None。"""
    import math

    try:
        result = float(value.strip())
    except ValueError:
        return None
    return result if math.isfinite(result) else None


def gpu_snapshot():
    """读取显存和利用率；WSL2 未提供利用率时记录缺失，显存仍必须可测。"""
    line = subprocess.check_output(
        [nvidia_smi_path(), "-i", GPU_INDEX,
         "--query-gpu=uuid,memory.total,memory.free,utilization.gpu",
         "--format=csv,noheader,nounits"], text=True, timeout=8,
    )
    fields = line.strip().split(",")
    if len(fields) != 4:
        raise RuntimeError("无法读取 GPU 资源，请检查 nvidia-smi 输出和 GPU_INDEX。")
    uuid, total, free, util = fields
    total, free, util = (nvidia_number(value) for value in (total, free, util))
    if total is None or free is None or not 0 <= free <= total or total <= 0:
        raise RuntimeError("当前驱动未提供可用显存信息，无法完成显存预检。请更新 Windows/WSL2 驱动后重试。")
    if util is not None and not 0 <= util <= 100:
        util = None
    return dict(uuid=uuid.strip(), total_mib=int(total), free_mib=int(free), util_pct=util)


def wait_for_idle_gpu(minimum_mib, use_fraction=0, headroom_mib=3072):
    """连续三次核验可用显存和空闲状态；利用率缺失时要求显式确认，并将确认写入证据。"""
    import math

    deadline = time.monotonic() + 180
    streak = []
    while time.monotonic() < deadline:
        sample = gpu_snapshot()
        required = math.ceil(max(minimum_mib, sample["total_mib"] * use_fraction + headroom_mib))
        if required >= sample["total_mib"]:
            raise RuntimeError(f"当前配置要求 {required / 1024:.1f} GiB 可用显存，超过实际可用容量范围。请检查 GPU_PROFILE。")
        if sample["util_pct"] is None:
            if not ALLOW_UNKNOWN_GPU_UTILIZATION:
                raise RuntimeError("WSL2/驱动没有提供 GPU 利用率。请先确认 Windows 上没有其他 GPU 计算任务，再将配置单元的 ALLOW_UNKNOWN_GPU_UTILIZATION 设为 True。显存预检仍会执行。")
            idle = True
            sample["utilization_check"] = "manual_confirmation"
        else:
            idle = sample["util_pct"] <= 10
            sample["utilization_check"] = "measured"
        sample["required_free_mib"] = required
        if sample["free_mib"] >= required and idle:
            streak.append(sample)
            if len(streak) == 3:
                return streak
        else:
            streak.clear()
        time.sleep(2)
    raise RuntimeError(f"GPU {GPU_INDEX} 空闲检查超时；需要 {required / 1024:.1f} GiB 可用显存，末次采样：{sample}")



```

### 首次运行：下载和加载分别看进度

先按 [README](./README.md) 创建环境。在两个 Gemma 模型页面取得访问权限后，在终端运行 `hf auth login`，再把下面配置中的 `GEMMA_MODE` 改为 `smoke` 或 `full`。不要把访问令牌写进 Notebook。

默认填写 Hugging Face 模型 ID，首次执行会先下载，显示**已完成文件数 / 总文件数**进度条，并显示单文件的字节进度；已有完整缓存时直接复用。也可以将 `GEMMA_TARGET`、`GEMMA_DRAFT` 改为已下载的本地目录。下载完成、词表检查完成、目标模型加载完毕、草稿模型加载完毕都会分别显示。单个文件大小不同，文件数比例与字节比例不是同一个指标。

下载和加载不计入后续生成耗时。模型加载步骤在不能确定总量时显示不定进度条，完成后才标记为已完成。


```python
def model_files_ready(directory):
    """检查配置与完整权重分片是否存在，避免把只有 config 的下载目录当成完整模型。"""
    import json
    from pathlib import Path

    root = Path(directory)
    if not (root / "config.json").is_file():
        return False
    indexes = list(root.glob("*.safetensors.index.json")) + list(root.glob("pytorch_model*.bin.index.json"))
    if indexes:
        for index in indexes:
            shards = set(json.loads(index.read_text(encoding="utf-8"))["weight_map"].values())
            if not shards or not all((root / shard).is_file() and (root / shard).stat().st_size > 0 for shard in shards):
                return False
        return True
    weights = list(root.glob("*.safetensors")) + list(root.glob("pytorch_model*.bin"))
    return bool(weights) and all(weight.stat().st_size > 0 for weight in weights)


def prepare_model_assets(source, label, fallback_repo=None):
    """优先复用完整本地权重或缓存；缺少权重时显示文件进度并下载，返回可直接加载的本地目录。"""
    import re
    from pathlib import Path
    from huggingface_hub import snapshot_download
    from huggingface_hub.utils import enable_progress_bars, tqdm

    source = str(source).strip()
    if not source:
        raise ValueError("模型路径或 Hugging Face 模型 ID 不能为空")
    local = Path(source).expanduser()
    if model_files_ready(local):
        print(f"✓ {label} 本地权重已就绪，跳过下载", flush=True)
        return str(local.resolve())
    is_repo = bool(re.fullmatch(r"[\w.-]+/[\w.-]+", source)) and not local.exists() and not source.startswith((".", "models/"))
    repo_id = source if is_repo else fallback_repo
    if repo_id is None:
        raise FileNotFoundError(f"{label} 权重目录不存在或分片不完整：{source}。请填写完整本地目录或 Hugging Face 模型 ID。")
    if not is_repo and local.exists() and not local.is_dir():
        raise ValueError(f"模型保存位置必须是目录：{source}")

    if is_repo:
        # 先离线检查缓存，完整缓存可直接使用，不必为下载检查联网。
        try:
            cached = snapshot_download(repo_id, local_files_only=True)
        except (OSError, ValueError):
            cached = None
        if cached and model_files_ready(cached):
            print(f"✓ {label} 缓存权重已就绪，跳过下载", flush=True)
            return cached

    class ModelDownloadProgress(tqdm):
        """把下载文件总数画成 Jupyter 原生 HTML 进度条，无需额外安装 ipywidgets。"""

        def display(self, msg=None, pos=None):
            """刷新已完成文件数；每个权重文件的字节进度仍由 Hugging Face 显示。"""
            from html import escape
            from IPython.display import HTML, display

            total = self.total or 0
            count = self.n
            view = HTML(
                f'<div role="status"><strong>{escape(label)} · 下载文件 {count}/{total}</strong>'
                f'<br><progress value="{count}" max="{max(total, 1)}" style="width:min(100%,36rem)"></progress></div>'
            )
            handle = getattr(self, "notebook_handle", None)
            if handle is None:
                self.notebook_handle = display(view, display_id=True)
            else:
                handle.update(view)
            return True

    print(f"正在准备 {label}：{repo_id}，首次下载可能较久；已有文件会复用。", flush=True)
    enable_progress_bars()
    try:
        directory = snapshot_download(
            repo_id=repo_id,
            local_dir=None if is_repo else str(local),
            allow_patterns=["*.json", "*.safetensors", "*.model", "*.txt", "*.tiktoken"],
            max_workers=4,
            tqdm_class=ModelDownloadProgress,
        )
    except Exception as error:
        status = getattr(getattr(error, "response", None), "status_code", None)
        if status in (401, 403):
            raise RuntimeError(f"无法访问 {repo_id}。请先在模型页面取得访问权限，再在终端执行 hf auth login，然后重跑本单元。") from error
        raise RuntimeError(f"{label} 下载未完成。请检查网络和可用磁盘空间，重跑本单元可继续利用已有文件。具体原因见下方异常。") from error
    if not model_files_ready(directory):
        raise RuntimeError(f"{label} 下载后仍缺少配置或完整权重分片，请检查下载目录：{directory}")
    print(f"✓ {label} 权重下载及文件检查已完成", flush=True)
    return str(Path(directory).resolve())

```


```python
GEMMA_MODE = "off"  # off / smoke / full
GEMMA_TARGET=os.getenv("GEMMA_TARGET","google/gemma-3-1b-it")
GEMMA_DRAFT=os.getenv("GEMMA_DRAFT","google/gemma-3-270m-it")
GEMMA_GAMMAS=[2,4] if GEMMA_MODE=="smoke" else [1,2,4,6,8,10]
GEMMA_REPEATS=1 if GEMMA_MODE=="smoke" else 3
GEMMA_NEW=16 if GEMMA_MODE=="smoke" else 64
assert GEMMA_MODE in {"off","smoke","full"}

if GEMMA_MODE!="off":
    requested_device=os.getenv("GEMMA_CUDA_DEVICE",GPU_INDEX)
    if not requested_device.isdecimal():
        raise ValueError("GEMMA_CUDA_DEVICE 必须是当前 Kernel 中可见的数字设备号")
    import torch, transformers
    from transformers import AutoTokenizer,AutoModelForCausalLM
    if not torch.cuda.is_available(): raise RuntimeError("本章需 CUDA GPU")
    device=torch.device(f"cuda:{requested_device}")
    torch.cuda.set_device(device)
    torch.set_float32_matmul_precision("highest")
    dtype_name=os.getenv("GEMMA_DTYPE","float32")
    supported_dtypes={"float32":torch.float32,"bfloat16":torch.bfloat16,"float16":torch.float16}
    dtype=(torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16) if dtype_name=="auto" else supported_dtypes[dtype_name]
    # 在实际加载前准备权重；完整本地目录或缓存会跳过下载。
    GEMMA_TARGET = prepare_model_assets(GEMMA_TARGET, "Gemma 3 1B 目标模型")
    GEMMA_DRAFT = prepare_model_assets(GEMMA_DRAFT, "Gemma 3 270M 草稿模型")
    with experiment_progress('第四章 Gemma 权重加载', 2, '个模型') as progress:
        progress('正在检查 GPU 空闲状态', step='GPU 检查')
        GEMMA_PREFLIGHT = wait_for_idle_gpu(8*1024)
        progress('GPU 空闲检查已完成', step='GPU 检查', completed=True)
        progress('正在加载并核对两份词表', step='词表核对')
        tokenizer=AutoTokenizer.from_pretrained(GEMMA_TARGET)
        draft_tokenizer=AutoTokenizer.from_pretrained(GEMMA_DRAFT)
        assert tokenizer.get_vocab()==draft_tokenizer.get_vocab(), "两模型词表 ID 不一致"
        assert tokenizer.eos_token_id==draft_tokenizer.eos_token_id
        if tokenizer.pad_token_id is None: tokenizer.pad_token=tokenizer.eos_token
        progress('两份词表加载及核对已完成', step='词表核对', completed=True)
        kwargs=dict(dtype=dtype,device_map={"":device.index},attn_implementation="eager")
        progress('正在加载目标模型 Gemma 3 1B', step='目标模型')
        target_model=AutoModelForCausalLM.from_pretrained(GEMMA_TARGET,**kwargs).eval()
        progress('目标模型 Gemma 3 1B 加载完毕', 1, step='目标模型', completed=True)
        progress('正在加载草稿模型 Gemma 3 270M', step='草稿模型')
        draft_model=AutoModelForCausalLM.from_pretrained(GEMMA_DRAFT,**kwargs).eval()
        progress('草稿模型 Gemma 3 270M 加载完毕', 1, step='草稿模型', completed=True)
    assert target_model.config.vocab_size==draft_model.config.vocab_size
    print(torch.__version__,transformers.__version__,torch.cuda.get_device_name(device),dtype)
    print("Shared vocab:",len(tokenizer.get_vocab()))
    print("Allocated GiB:",round(torch.cuda.memory_allocated()/2**30,3))
else: print("SKIP: Gemma experiment disabled")
```

## 4.2 从 logits 手写草稿生成与核验

核心输入是 `[1, L]` 的 Token ID。草稿模型逐次取最后一个位置的 logits，连续提出 $\gamma$ 个 Token。随机采样时必须保存每一步的完整 q 分布，不能只保存 q(x)。

目标模型一次性处理 `[prefix, draft_1, ..., draft_gamma]`，取最后 $\gamma+1$ 个位置的 logits。这里 `logits_to_keep` 可以只保留所需位置，减少大词表输出显存（不代表避免所有历史 Transformer 计算）。

验证顺序：贪心使用 argmax 比较；随机使用第一章推导的接受概率与修正分布；所有草稿都被接受时从目标的最后一个分布再生成一个 Token。

```python
def pick_token(logits,do_sample=False,temperature=1.):
    """贪心模式取最大 logit；采样模式先算温度缩放后的概率，再返回抽中的词元和完整分布。"""
    if not do_sample: return logits.argmax(dim=-1,keepdim=True),None
    if temperature<=0: raise ValueError("随机采样 temperature 必须为正")
    probs=(logits.float()/temperature).softmax(dim=-1)
    return torch.multinomial(probs,1),probs

def final_logits(model,ids,keep=1):
    """对整段输入做无缓存前向，只保留末尾 keep 个位置的词表 logits，供预测下一词元或批量核验。"""
    return model(input_ids=ids,use_cache=False,logits_to_keep=keep).logits

def draft_tokens(model,prefix,gamma,do_sample,temperature):
    """让小模型在不断延长的前缀上逐个起草。返回拼好的输入、各草稿词元及采样时的完整 q 分布。"""
    ids=prefix; proposals=[]; qs=[]
    for _ in range(gamma):
        x,q_dist=pick_token(final_logits(model,ids)[:,-1,:],do_sample,temperature)
        proposals.append(x); qs.append(q_dist)
        ids=torch.cat([ids,x],dim=1)
    return ids,proposals,qs

def manual_spec_step(target,draft,prefix,gamma,do_sample=False,temperature=1.):
    """完成一次起草、目标核验和首次拒绝修正。返回本轮提交的词元张量、接受的草稿数和总提议数。"""
    if gamma<1: raise ValueError("gamma 必须 >= 1")
    with torch.inference_mode():
        full,proposals,qs=draft_tokens(draft,prefix,gamma,do_sample,temperature)
        # 首个草稿用原前缀最后一位的 logits 核验，最后一位则预测额外词元。
        logits=final_logits(target,full,gamma+1)
        assert logits.shape[1]==gamma+1
        accepted=[]
        for i,x in enumerate(proposals):
            row=logits[:,i,:]
            if not do_sample:
                corrected=row.argmax(dim=-1,keepdim=True)
                ok=bool((x==corrected).item())
            else:
                p_dist=(row.float()/temperature).softmax(dim=-1)
                q_dist=qs[i]
                # 接受只需候选 x 的两个概率；拒绝修正需要整份 p 和 q。
                ratio=(p_dist.gather(-1,x)/q_dist.gather(-1,x)).clamp(max=1.)
                ok=bool((torch.rand_like(ratio)<ratio).item())
                if not ok:
                    residual=(p_dist-q_dist).clamp_min(0.)
                    total=residual.sum(dim=-1,keepdim=True)
                    if not bool((total>0).item()): raise RuntimeError("修正分布为零，请检查数值")
                    corrected=torch.multinomial(residual/total,1)
            if not ok:
                # 修正改变了前缀，后续草稿是在旧前缀上产生的，必须丢弃。
                return torch.cat(accepted+[corrected],dim=1),len(accepted),gamma
            accepted.append(x)
        bonus,_=pick_token(logits[:,-1,:],do_sample,temperature)
        return torch.cat(accepted+[bonus],dim=1),gamma,gamma
```

## 4.3 完整生成循环和普通解码基线

为公平验证手写算法，两组都关闭缓存、使用相同目标模型、相同前缀和相同输出预算。这里固定生成长度（忽略 EOS）以比较相同工作量；正常聊天服务应在 EOS 时停止。每轮最多起草 `remaining-1` 个 Token，留一个位置给修正或额外 Token。

```python
def encode_prompt(text):
    """使用目标词表和聊天模板编码输入，返回实验 GPU 上形状为 [1, L] 的词元张量。"""
    ids=tokenizer.apply_chat_template([{"role":"user","content":text}],
                                      tokenize=True,add_generation_prompt=True,return_tensors="pt")
    # 兼容不同 Transformers 版本的张量或 BatchEncoding 返回值。
    if not torch.is_tensor(ids): ids=ids["input_ids"]
    return ids.to(device)

def manual_baseline(target,prefix,max_new,do_sample=False,temperature=1.):
    """用目标模型无缓存逐步生成固定长度的输出。每新增一个词元就做一次目标前向。"""
    ids=prefix
    with torch.inference_mode():
        for _ in range(max_new):
            x,_=pick_token(final_logits(target,ids)[:,-1,:],do_sample,temperature)
            ids=torch.cat([ids,x],dim=1)
    return ids[:,prefix.shape[1]:],dict(accepted=0,proposed=0,rounds=max_new)

def manual_generate(target,draft,prefix,max_new,gamma=4,do_sample=False,temperature=1.):
    """重复推测轮次直到输出预算用完，返回新增词元和草稿计数。修正词元和奖励词元也计入预算。"""
    ids=prefix; accepted=proposed=rounds=0
    with torch.inference_mode():
        while ids.shape[1]-prefix.shape[1]<max_new:
            remaining=max_new-(ids.shape[1]-prefix.shape[1])
            # 只剩一个位置时直接问目标模型，避免推测轮次越过输出预算。
            if remaining==1:
                out,_=pick_token(final_logits(target,ids)[:,-1,:],do_sample,temperature)
            else:
                out,a,d=manual_spec_step(target,draft,ids,min(gamma,remaining-1),do_sample,temperature)
                accepted+=a; proposed+=d
            ids=torch.cat([ids,out],dim=1); rounds+=1
    return ids[:,prefix.shape[1]:],dict(accepted=accepted,proposed=proposed,rounds=rounds)

def timed_cuda(fn):
    """在起止处同步同一张卡，返回函数结果和墙钟秒数，使 GPU 的异步执行包含在计时内。"""
    torch.cuda.synchronize(device); t0=time.perf_counter()
    result=fn(); torch.cuda.synchronize(device)
    return result,time.perf_counter()-t0
```

## 4.4 观察实际核验结果并检查正确性

先对简单问题生成固定长度，打印 baseline 和推测解码结果以及接受率。贪心模式比较 Token ID，而不是仅比较解码后的文字。对于随机采样，仅展示算法能运行，不能用相同种子的单次结果判断分布是否一致（第二章已经统计验证数学机制）。

```python
if GEMMA_MODE!="off":
    with experiment_progress('第四章 Gemma 手写核验', 3, '项检查') as progress:
        progress('正在预热两种方式', step='预热')
        prefix=encode_prompt("Count from 1 to 20.")
        with torch.inference_mode():
            target_model(input_ids=prefix,logits_to_keep=1,use_cache=False)
            draft_model(input_ids=prefix,logits_to_keep=1,use_cache=False)
        # 两个模式各自预热，CUDA 计时同步。
        manual_baseline(target_model,prefix,4)
        manual_generate(target_model,draft_model,prefix,4,2)
        progress('两种方式预热已完成', step='预热', completed=True)
        progress('正在运行无缓存基线', step='基线')
        (base_ids,base_stats),tb=timed_cuda(lambda:manual_baseline(target_model,prefix,GEMMA_NEW))
        progress('无缓存基线测量已完成', 1, step='基线', completed=True)
        progress('正在运行贪心推测解码', step='贪心核验')
        (spec_ids,stats),ts=timed_cuda(lambda:manual_generate(target_model,draft_model,prefix,GEMMA_NEW,4))
        match=torch.equal(base_ids,spec_ids)
        print("Baseline:",tokenizer.decode(base_ids[0],skip_special_tokens=True))
        print("Speculative:",tokenizer.decode(spec_ids[0],skip_special_tokens=True))
        print("Token ID match:",match)
        if not match:
            idx=(base_ids!=spec_ids).nonzero()[0,1].item()
            print("首个不同的位置:",idx,"baseline/spec:",base_ids[0,idx].item(),spec_ids[0,idx].item())
        print(stats,"acceptance_rate:",stats["accepted"]/max(1,stats["proposed"]))
        print(f"uncached baseline={tb:.3f}s, manual speculative={ts:.3f}s, speedup={tb/ts:.3f}x")
        progress('贪心推测解码测量已完成', 1, step='贪心核验', completed=True)
        progress('正在检查随机修正路径', step='随机修正')
        torch.manual_seed(1234)
        random_ids,random_stats=manual_generate(target_model,draft_model,prefix,8,3,True,.8)
        progress('随机修正路径已运行', 1, step='随机修正', completed=True)
        progress('正在保存并检查结果', step='结果保存')
        print("随机采样示例:",tokenizer.decode(random_ids[0],skip_special_tokens=True),random_stats)
        OUT.mkdir(parents=True,exist_ok=True)
        (OUT/"gemma_manual.json").write_text(json.dumps(dict(
            baseline_ids=base_ids[0].tolist(),speculative_ids=spec_ids[0].tolist(),ids_match=match,
            baseline_seconds=tb,speculative_seconds=ts,greedy=stats,random_ids=random_ids[0].tolist(),
            sampling=random_stats),indent=2),encoding="utf-8")
        # 接受率 0% 或 100% 都可能合法；检查计数范围，另行提示分支覆盖。
        for label, counts in (("贪心核验", stats), ("随机采样", random_stats)):
            proposed, accepted = counts.get("proposed"), counts.get("accepted")
            if proposed is None or accepted is None or not 0 <= accepted <= proposed:
                raise RuntimeError(f"{label}草稿计数缺失或越界：{counts}；原始结果已保存")
        if not match:
            raise RuntimeError("手写贪心路径与普通解码的词元不一致；原始结果已保存")
        if stats["accepted"] == 0:
            print("本次贪心示例没有接受草稿，接受率为 0%；这仍是有效结果。")
        if random_stats["accepted"] == random_stats["proposed"]:
            print("本次随机示例未触发拒绝修正；可更换种子或提示词观察该分支。")
        progress('结果已保存，手写路径检查已通过', step='结果保存', completed=True)
else: print("SKIP: 未加载真实 Gemma 模型")
```

## 4.5 性能实验：不同草稿长度与框架优化

参考原 Colab 的性能实验，比较短提示和长提示，并扫描不同 gamma。此处不是把手写无缓存算法当作生产实现，而是用 Transformers 的 `generate` 比较：

1. **普通解码**：目标模型 + KV Cache。
2. **Assisted Generation**：目标模型 + 270M 草稿模型，固定 `num_assistant_tokens`，使用框架缓存管理。
3. **Prompt Lookup**：使用输入中重复出现的 n-gram 生成候选，不额外加载草稿模型（用于理解参考教程中的 n-gram 对照）。

三组都以 `max_new_tokens` 固定长度。实测 Transformers 4.57.6 中，固定 `min_new_tokens` 会触发 Assisted Generation 不支持的长度处理器。设 `eos_token_id=[]` 禁用 EOS 停止，同时让 Prompt Lookup 仍拿到可用于比较的空列表。每轮最多提交剩余预算减一的候选供核验，给目标模型保留一个位置，防止候选方法越过输出预算。框架和手写路径分别在各自的基线下比较。设置 `num_assistant_tokens_schedule='constant'` 以避免自适应策略改变扫描的草稿长度；置信度阈值为 0。实验钩子基于 Transformers 4.57.6，记录实际候选长度和框架报告的匹配数，末轮停止边界遵循框架自己的计数。短提示内可能找不到可复用片段，因此 n-gram 提议数为 0 也是有效结果。

```python
GEMMA_PROMPTS={
    "short":"Count from 1 to 20.",
    "long":"Split this passage into sentences, one sentence per line.\n" +
            ("The rain stopped in the morning. People walked through the park. "
             "A small bird landed on the bench. The sun appeared behind the clouds. ")*9,
}

def hf_generate(prefix,max_new,method,gamma=0,measure_counts=False):
    """用 Transformers 的缓存生成接口运行基线、小模型提议或 Prompt Lookup，返回新增词元和每轮候选计数。"""
    from unittest.mock import patch
    kwargs=dict(input_ids=prefix,attention_mask=torch.ones_like(prefix),
                do_sample=False,max_new_tokens=max_new,eos_token_id=[],use_model_defaults=False,
                min_length=0,min_new_tokens=None,pad_token_id=tokenizer.pad_token_id,use_cache=True)
    if method=="assistant":
        cfg=draft_model.generation_config
        cfg.do_sample=False
        cfg.num_assistant_tokens=gamma
        cfg.num_assistant_tokens_schedule="constant"
        cfg.assistant_confidence_threshold=0.0
        kwargs["assistant_model"]=draft_model
    elif method=="ngram":
        kwargs["prompt_lookup_num_tokens"]=gamma
    counts=[]
    create=target_model._get_candidate_generator

    def observe_candidate(*args,**options):
        """包装本轮的框架候选生成器，只加输出预算约束和计数记录，保留原有候选策略。"""
        candidate=create(*args,**options)
        propose=candidate.get_candidates
        update=candidate.update_candidate_strategy

        def counted_propose(input_ids):
            """取得框架提出的候选，按剩余预算裁剪候选词元和对应 logits，并记录送去核验的词元数。"""
            new_ids,logits=propose(input_ids)
            length=input_ids.shape[1]
            remaining=prefix.shape[1]+max_new-length
            # 为目标模型最后提交的一个词元保留预算。
            limit=min(new_ids.shape[1]-length,max(0,remaining-1))
            new_ids=new_ids[:,:length+limit]
            if logits is not None:
                logits=logits[:,:limit,:]
            if measure_counts:
                counts.append([limit,None])
            return new_ids,logits

        def counted_update(input_ids,scores,num_matches):
            """记录框架报告的匹配数并照常更新候选策略。计时结束后再把匹配数读回 CPU。"""
            if measure_counts:
                counts[-1][1]=num_matches
            return update(input_ids,scores,num_matches)

        candidate.get_candidates=counted_propose
        candidate.update_candidate_strategy=counted_update
        return candidate

    with torch.inference_mode():
        if method!="baseline":
            with patch.object(target_model,"_get_candidate_generator",observe_candidate):
                result=target_model.generate(**kwargs)
        else:
            result=target_model.generate(**kwargs)
    return result[:,prefix.shape[1]:],counts

def run_gemma_benchmark():
    """为每种负载和配置预热，轮换正式计时顺序，再按提示和重复编号比较基线词元及耗时。"""
    records=[]
    OUT.mkdir(parents=True,exist_ok=True)
    cases=GEMMA_PROMPTS if GEMMA_MODE=="full" else {"short":GEMMA_PROMPTS["short"]}
    configs=[("baseline",0)]+[(m,g) for g in GEMMA_GAMMAS for m in ("assistant","ngram")]
    env=dict(preflight=GEMMA_PREFLIGHT,unknown_utilization_confirmed=ALLOW_UNKNOWN_GPU_UTILIZATION,target=GEMMA_TARGET,draft=GEMMA_DRAFT,torch=torch.__version__,
             transformers=transformers.__version__,device=torch.cuda.get_device_name(device),
             dtype=str(dtype),gammas=GEMMA_GAMMAS,prompts=cases,repeats=GEMMA_REPEATS,max_new=GEMMA_NEW)
    (OUT/"gemma_environment.json").write_text(json.dumps(env,indent=2),encoding="utf-8")
    total = len(cases) * len(configs) * GEMMA_REPEATS
    with experiment_progress('第四章 Gemma 框架对照', total, '正式请求') as progress:
        for case,prompt in cases.items():
            prefix=encode_prompt(prompt)
            for method,gamma in configs:
                for warmup in range(2):
                    progress(f'{case} · {method} γ={gamma} · 正在预热 {warmup+1}/2',
                             step=f'{case} · {method} γ={gamma} · 预热')
                    hf_generate(prefix,GEMMA_NEW,method,gamma)
                progress(f'{case} · {method} γ={gamma} · 预热已完成',
                         step=f'{case} · {method} γ={gamma} · 预热', completed=True)
            for rep in range(GEMMA_REPEATS):
                shift=rep%len(configs)
                order=configs[shift:]+configs[:shift]
                if rep%2:
                    order=list(reversed(order))
                for rank,(method,gamma) in enumerate(order):
                    request_step=f'{case} · 第 {rep+1} 轮 · {method} γ={gamma}'
                    progress(f'{request_step} · 正在测量', step=request_step)
                    torch.cuda.reset_peak_memory_stats(device)
                    (ids,counts),elapsed=timed_cuda(lambda:hf_generate(prefix,GEMMA_NEW,method,gamma,True))
                    seq=ids[0].tolist()
                    if any(n is None for _,n in counts) or (method!="baseline" and not counts):
                        raise RuntimeError(f"{method} 的实际候选记录不完整")
                    # 把 GPU 上的计数读回 CPU 放在计时之后。
                    pairs=[(p,int(n)) for p,n in counts]
                    if any(not 0<=n<=p for p,n in pairs):
                        raise RuntimeError(f"{method} 的接受数不能超过提议数：{pairs}")
                    records.append(dict(case=case,method=method,gamma=gamma,rep=rep,rank=rank,
                                        prompt_tokens=prefix.shape[1],output_tokens=len(seq),
                                        seconds=elapsed,tokens_per_s=len(seq)/elapsed,
                                        token_ids=seq,verification_counts=pairs,
                                        draft_proposed=sum(p for p,_ in pairs),
                                        draft_accepted=sum(n for _,n in pairs),
                                        peak_allocated_mib=torch.cuda.max_memory_allocated(device)/2**20))
                    (OUT/"gemma_raw.json").write_text(json.dumps(records,ensure_ascii=False,indent=2),encoding="utf-8")
                    progress(f'{request_step} · 测量完成，结果已保存',
                             1, step=request_step, completed=True)
                print(f"Gemma：{case}，已完成第 {rep+1}/{GEMMA_REPEATS} 次",flush=True)
        progress('正在复核输出和草稿计数', step='输出核对')
        baselines={(r["case"],r["rep"]):r for r in records if r["method"]=="baseline"}
        for row in records:
            base=baselines[row["case"],row["rep"]]
            row["ids_match"]=row["token_ids"]==base["token_ids"]
            row["first_difference"]=next(
                (i for i,(expected,actual) in enumerate(zip(base["token_ids"],row["token_ids"])) if expected!=actual),
                None,
            )
            row["equal_length"]=row["output_tokens"]==base["output_tokens"]==GEMMA_NEW
            row["pair_speedup"]=base["seconds"]/row["seconds"]
        (OUT/"gemma_raw.json").write_text(json.dumps(records,ensure_ascii=False,indent=2),encoding="utf-8")
        # 逐轮计数已检查范围；0% 接受率保留为有效结果，不因此使性能实验失败。
        if not any(r["draft_accepted"] > 0 for r in records if r["method"] == "assistant"):
            print("草稿模型本次接受率为 0%；保留完整记录，结合输出检查与耗时解释结果。", flush=True)
        progress('输出和草稿计数复核已完成，正式结果已保存', step='输出核对', completed=True)
    return pd.DataFrame(records)

if GEMMA_MODE!="off":
    gemma_raw=run_gemma_benchmark()
else: print("SKIP: Gemma benchmark disabled")

```


```python
if GEMMA_MODE!="off":
    gemma_summary=gemma_raw.groupby(["case","method","gamma"],as_index=False).agg(
        latency_s=("seconds","median"),tokens_per_s=("tokens_per_s","median"),
        output_tokens=("output_tokens","median"),ids_match=("ids_match","all"),
        equal_length=("equal_length","all"),speedup=("pair_speedup","median"),
        proposed=("draft_proposed","sum"),accepted=("draft_accepted","sum"),
        peak_allocated_mib=("peak_allocated_mib","max"))
    gemma_summary["acceptance_rate"]=gemma_summary.accepted/gemma_summary.proposed.replace(0,np.nan)
    gemma_summary["quality_passed"]=gemma_summary.ids_match & gemma_summary.equal_length
    gemma_summary.loc[~gemma_summary.quality_passed,"speedup"]=np.nan
    display(gemma_summary.round(4))
    gemma_summary.to_csv(OUT/"gemma_summary.csv",index=False)
    for (case,method),g in gemma_summary[gemma_summary.method!="baseline"].groupby(["case","method"]):
        plt.plot(g.gamma,g.speedup,marker="o",label=f"{case}/{method}")
    plt.axhline(1,linestyle="--"); plt.xlabel("Gamma"); plt.ylabel("Speedup"); plt.legend(); plt.show()
    print("✓ 汇总表和速度曲线已生成，文件已保存到", OUT/"gemma_summary.csv")
else: print("无 GPU 实测数据；开启并运行实验后再显示。")

```

## 4.6 读图与实验结果解读

完成前面的对照实验后，我们得到了不同解码方式、不同草稿长度下的性能数据和加速比曲线。

接下来，我们需要学会如何阅读这些实验结果，并理解不同推测解码方案为什么会产生不同的加速效果。

### 4.6.1 如何看懂加速比曲线？

首先理解图中的横坐标、纵坐标和基准线。

| 图中元素 | 含义 | 如何理解 |
| --- | --- | --- |
| 横坐标 Gamma（γ） | 每轮允许生成的草稿 Token 数量上限 | 数值越大，每轮尝试生成的草稿越多 |
| 纵坐标 Speedup | 相对于普通自回归解码的加速比 | 大于 1 表示加速，小于 1 表示减速 |
| 水平虚线 y=1 | 普通自回归解码的性能基准 | 曲线在虚线上方表示获得了加速收益，在虚线下方则表示推理变慢 |

例如，假设普通自回归解码需要 3 秒，而推测解码只需要 2 秒，那么加速比为：

$$
\text{Speedup}=\frac{3}{2}=1.5
$$

这意味着推测解码的生成速度是普通解码的 1.5 倍，推理耗时减少了约 33.3%。

| Speedup | 如何理解 |
| --- | --- |
| 0.5× | 推理耗时变为原来的 2 倍 |
| 0.8× | 推理耗时增加了 25% |
| 1.0× | 推理速度基本不变 |
| 1.5× | 推理耗时减少约 33.3% |
| 2.0× | 推理耗时减少 50% |
| 3.0× | 推理耗时减少约 66.7% |

需要注意，当加速比非常接近 1 时，还需要结合多次实验的耗时波动，判断是否存在稳定的性能收益。

### 4.6.2 图中的四条曲线分别代表什么？

本实验设置了两种输入负载（short 和 long），并分别使用双模型推测解码和 Prompt Lookup 进行测试，因此图中共有四条曲线。

| 曲线名称 | 输入负载 | 解码方式 |
| --- | --- | --- |
| short/assistant | 短 Prompt | Gemma 270M 生成草稿，Gemma 1B 负责核验 |
| long/assistant | 长 Prompt | Gemma 270M 生成草稿，Gemma 1B 负责核验 |
| short/ngram | 短 Prompt | 使用 Prompt Lookup 生成草稿，Gemma 1B 负责核验 |
| long/ngram | 长 Prompt | 使用 Prompt Lookup 生成草稿，Gemma 1B 负责核验 |

其中：

- **assistant**：使用独立的小语言模型预测后续 Token。
- **ngram**：不使用额外的草稿模型，而是通过匹配已有 Token 序列生成草稿。
- **short**：使用较短的输入 Prompt，本实验中为数数任务。
- **long**：使用较长的输入 Prompt，本实验中包含较多重复文本。

特别注意，short 和 long 指的是两种不同的输入负载，而不是生成短回答和长回答。两种负载使用相同的新增 Token 预算。

此外，曲线上的每一个点都代表某种实验配置下多次重复测量的汇总结果，而不是单次生成过程中的速度变化。

### 4.6.3 如何看懂实验结果表？

除了加速比曲线，实验还记录了推理耗时、生成速度、接受率、显存占用和输出一致性等指标。

| 字段 | 中文含义 | 如何理解 |
| --- | --- | --- |
| `case` | 输入负载 | short 或 long |
| `method` | 解码方式 | baseline、assistant 或 ngram |
| `gamma` | 草稿长度上限 | 每轮最多尝试生成多少个草稿 Token |
| `latency_s` | 推理耗时（秒） | 越小越好，取多次重复实验的中位数 |
| `tokens_per_s` | Token 生成速度 | 每秒能够生成多少个 Token，越大越好 |
| `output_tokens` | 输出 Token 数量 | 用于确认不同方案的生成工作量是否一致 |
| `speedup` | 加速比 | 相对于普通自回归解码的速度提升倍数 |
| `proposed` | 草稿提议数量 | 草稿模块总共生成了多少个候选 Token |
| `accepted` | 草稿接受数量 | 有多少个草稿 Token 最终被目标模型接受 |
| `acceptance_rate` | 草稿接受率 | 被接受的草稿 Token 占全部草稿的比例 |
| `ids_match` | Token 序列一致性 | 输出 Token ID 序列是否与普通解码一致 |
| `equal_length` | 输出长度一致性 | 输出 Token 数量是否与普通解码一致 |
| `quality_passed` | 质量检查是否通过 | 是否满足本实验的输出一致性要求 |
| `peak_allocated_mib` | 峰值已分配显存 | PyTorch 记录的峰值显存分配量，单位为 MiB |

其中，建议重点关注以下五个指标：

- **latency_s**：推理究竟花费了多少时间？
- **tokens_per_s**：每秒能够生成多少个 Token？
- **speedup**：相比普通解码快了多少？
- **acceptance_rate**：生成的草稿有多少真正被利用？
- **quality_passed**：加速后是否仍然满足输出正确性要求？

### 4.6.4 如何理解草稿接受率？

假设某组实验中：

- 草稿模块总共生成了 100 个候选 Token。
- 目标模型最终接受了其中 75 个 Token。

那么草稿接受率为：

$$
\text{Acceptance Rate}
=\frac{\text{Accepted Tokens}}{\text{Proposed Tokens}}
=\frac{75}{100}
=75\%
$$

接受率越高，说明生成的草稿中被浪费的部分越少。

但是，**接受率高并不意味着推理速度一定更快。**

例如，假设存在以下两种推测解码方案：

| 方案 | 草稿接受率 | 草稿生成成本 | 最终加速比 |
| --- | --- | --- | --- |
| 方案 A | 90% | 较高 | 1.2× |
| 方案 B | 70% | 较低 | 1.5× |

虽然方案 A 的接受率更高，但由于生成草稿本身需要花费更多时间，最终反而是方案 B 的推理速度更快。

上述数据仅用于说明原理，并非本实验的实测结果。

这也是为什么在分析推测解码的性能时，不能只看接受率，而是需要结合实际推理耗时和加速比进行综合判断。

另外，普通自回归解码（Baseline）不生成草稿，因此不存在草稿接受率。结果表中的 `NaN` 表示该指标不适用，而不是接受率为 0%。

### 4.6.5 为什么增加草稿长度不一定能够提高推理速度？

在阅读曲线时，重点观察随着 Gamma 增大，加速比是如何变化的。

理论上，增加草稿长度可以让目标模型在一次核验中接受更多 Token，从而减少目标模型的前向传播次数。

但是，草稿长度增加也可能带来以下问题：

- 草稿模型需要花费更多时间生成候选 Token。
- 目标模型需要核验更多位置。
- 如果前面的草稿被拒绝，后续草稿也会被丢弃。
- 无效草稿过多时，额外计算成本可能超过加速收益。

因此，随着 Gamma 增大，加速比可能出现三种情况：

| 曲线变化 | 可能的原因 |
| --- | --- |
| 加速比持续上升 | 增加草稿长度带来的收益超过了额外计算成本 |
| 加速比先上升后下降 | 存在一个较合适的草稿长度，继续增加会产生过多额外开销 |
| 加速比持续下降 | 草稿质量不足，或者草稿生成与核验成本过高 |

这说明推测解码并不是草稿越长越好，而是需要通过实际实验找到适合当前模型和任务的草稿长度。

### 4.6.6 为什么 Prompt Lookup 在不同任务中的表现可能不同？

双模型推测解码依靠小模型预测后续 Token，而 Prompt Lookup 则通过查找已有 Token 序列中的重复片段生成草稿。

两种方法的特点不同：

| 解码方式 | 优势 | 局限性 |
| --- | --- | --- |
| 双模型推测解码 | 能够预测历史文本中没有出现过的新内容 | 需要额外的草稿模型和计算资源 |
| Prompt Lookup | 不需要额外的草稿模型，生成草稿的成本通常较低 | 依赖已有 Token 序列中是否存在可复用片段 |

在本实验的 long 负载中，输入包含较多重复段落，因此 Prompt Lookup 有机会找到合适的候选 Token。

而在 short 数数任务中，虽然原始 Prompt 较短，但随着模型不断生成新的 Token，历史输出中也可能出现可以复用的片段。

因此，Prompt Lookup 的性能不仅取决于输入 Prompt 的长度，更取决于已有序列中是否存在可匹配、且能够被目标模型接受的内容。

不能仅根据本实验的结果就认为 Prompt Lookup 在所有长文本任务中都表现更好。

### 4.6.7 阅读实验结果时需要注意什么？

为了避免对实验数据产生错误理解，需要注意以下几点：

1. **先检查正确性，再比较速度。** 本实验采用贪心解码，因此需要检查推测解码生成的 Token 序列是否与普通解码一致。未通过质量检查的配置，其加速比会被置为空值。

2. **保证输出工作量一致。** 比较推理耗时时，应首先确认不同方案生成了相同数量的 Token，避免因为某种方案提前结束生成而得到不公平的加速结果。

3. **区分推理耗时与模型加载耗时。** 本实验记录的推理耗时不包含模型下载、模型加载和预热时间。

4. **正确理解加速比的统计方式。** 本实验先计算相同负载、相同重复编号下的配对耗时比，再取中位数。因此，直接使用两组推理耗时的中位数相除，不一定能得到完全相同的结果。

5. **正确理解显存指标。** `peak_allocated_mib` 是 PyTorch 记录的峰值已分配显存，并不等于 `nvidia-smi` 显示的整张显卡占用量。本实验同时保留目标模型和草稿模型，因此不能直接使用该指标推断 Prompt Lookup 独立部署时的最低显存需求。

6. **不要将单次实验结论直接推广到所有场景。** 推测解码的实际性能还受到模型规模、GPU 硬件、输入内容、输出长度、草稿长度和并发量等因素的影响。本实验的生成速度是在 batch=1 条件下测得的。

### 4.6.8 如何从实验结果中得出结论？

接下来的代码将自动从每条曲线中筛选出通过质量检查且加速比最高的实验配置，并展示对应的草稿长度、接受率和生成速度。

通过这些结果，我们可以回答以下几个问题：

- 双模型推测解码和 Prompt Lookup，哪种方法在当前任务中表现更好？
- 不同输入负载下，较合适的草稿长度分别是多少？
- 接受率最高的配置是否也是推理速度最快的配置？
- 推测解码是否在保证输出一致性的前提下获得了实际加速？

该过程仅对已经生成的实验结果进行统计和分析，不会重新运行 GPU 实验。

> **本节核心理解**
>
> 评价一种推测解码方案，不能只看草稿接受率，也不能只看草稿长度。
>
> 首先需要保证输出正确性，然后通过推理耗时、Token 生成速度和加速比判断其实际价值。
>
> 推测解码的最终目标，是在保证目标模型输出正确性的前提下，降低每个有效输出 Token 的平均生成成本。

```python
def explain_gemma_results(results):
    """按负载与方法挑出本次有效加速比最高的配置，并把耗时、接受率和适用范围解释出来。"""
    import numpy as np
    import pandas as pd

    rows = []
    candidates = results[results.method != "baseline"]
    for (case, method), group in candidates.groupby(["case", "method"]):
        valid = group[group.quality_passed.fillna(False) & np.isfinite(group.speedup) & (group.speedup > 0)]
        if valid.empty:
            rows.append({"曲线": f"{case}/{method}", "本次结果解读": "没有通过输出检查且计时有效的配置，先检查原始记录。"})
            continue
        best = valid.loc[valid.speedup.idxmax()]
        speed = float(best.speedup)
        if speed > 1:
            timing = f"本次配对耗时约减少 {100 * (1 - 1 / speed):.1f}%"
        elif speed < 1:
            timing = f"本次配对耗时约增加 {100 * (1 / speed - 1):.1f}%，扫描范围内尚未加速"
        else:
            timing = "本次与基线持平"
        scope = "本题包含重复文本，适合片段复用；换任务需重测。" if case == "long" and method == "ngram" else "只代表当前提示、输出预算和硬件下的测量。"
        excluded = len(group) - len(valid)
        if excluded:
            scope += f"另有 {excluded} 档配置未进入有效比较，请检查原始表。"
        rows.append({"曲线": f"{case}/{method}", "本次最好 γ": int(best.gamma),
                     "加速比中位数": round(speed, 4),
                     "生成耗时中位数（秒）": round(float(best.latency_s), 4),
                     "接受率": f"{100 * best.acceptance_rate:.1f}%" if pd.notna(best.acceptance_rate) else "无草稿或计数缺失",
                     "本次结果解读": timing + "；" + scope})
    return pd.DataFrame(rows)


if "gemma_summary" in globals():
    from IPython.display import display
    display(explain_gemma_results(gemma_summary))
else:
    print("尚无第四章汇总结果。先运行性能实验与绘图单元，再运行本单元；本单元不会加载 GPU 模型。")

```

## 4.7 运行后回答以下问题：

1. 为什么目标模型可以一次性核验多个草稿 Token？
2. 为什么第一个草稿 Token 被拒绝后，后续草稿必须全部丢弃？
3. 双模型推测解码为什么有时比普通自回归解码更慢？
4. Prompt Lookup 为什么不需要额外的草稿模型？
5. 为什么 Prompt Lookup 在文本抽取任务中的表现可能优于开放式问答？
6. 当历史序列中找不到相同的 N-gram 时，系统应该如何处理？
7. 在贪心解码条件下，三种方案生成的最终 Token 序列是否一致？
8. 如果输入是一个需要输出大量重复 HTML 标签的表格解析任务，哪种方案可能更有优势？为什么？
