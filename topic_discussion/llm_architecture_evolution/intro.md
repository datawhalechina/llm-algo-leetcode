# 大模型架构演进（LLM Architecture Evolution）

一个词元进模型后，怎样一步步变成下一词元的预测？先走一遍解码器的前向计算，再看模型怎样读取历史、更新状态和分配计算。

<a id="task-0-decoder-roadmap"></a>

## Task 0 · 解码器与架构基线

三篇正文把解码器主干、输入表示和 Transformer 块的残差更新连起来。[解码器与架构基线](https://hugging-infra.datawhale.cc/learn/llm-architecture-evolution/task-0.html)列了阅读顺序和对应的 LLaMA3 Block 练习。

## 学习路线

熟悉解码器主干后，可以按想弄清的部件继续读。例如，要估算解码缓存，从 Task 1 开始；要理解模型能读到多远的历史，从 Task 3 开始。

| 任务 | 解决什么问题 | 学习入口 |
|:---|:---|:---|
| Task 0 | 输入怎样经过解码器，形成下一词元的预测？ | [解码器与架构基线](https://hugging-infra.datawhale.cc/learn/llm-architecture-evolution/task-0.html) |
| Task 1 | 查询头怎样共享 KV，历史状态要占多少显存？ | [注意力表示与 KV 压缩](https://hugging-infra.datawhale.cc/learn/llm-architecture-evolution/task-1.html) |
| Task 2 | 归一化放在哪里，前馈网络怎样处理隐状态？ | [归一化与前馈网络](https://hugging-infra.datawhale.cc/learn/llm-architecture-evolution/task-2.html) |
| Task 3 | 位置怎样进入注意力，模型能读到哪些历史词元？ | [位置、访问范围与长上下文](https://hugging-infra.datawhale.cc/learn/llm-architecture-evolution/task-3.html) |
| Task 4 | 能否增加总参数量，同时控制每个词元的计算量？ | [MoE 与稀疏容量](https://hugging-infra.datawhale.cc/learn/llm-architecture-evolution/task-4.html) |
| Task 5 | 把历史压进递推状态后，模型还能保留和读取什么？ | [递推状态与混合记忆](https://hugging-infra.datawhale.cc/learn/llm-architecture-evolution/task-5.html) |
| Task 6 | 怎样从配置和模块树核对模型实际采用的结构？ | [架构审计与选型](https://hugging-infra.datawhale.cc/learn/llm-architecture-evolution/task-6.html) |

## 按需查阅

- 对张量形状还不熟悉，可先做 [Part 02 · 00 PyTorch 热身](../../02_PyTorch_Algorithms/00_PyTorch_Warmup.ipynb)。想从前向继续看到损失和参数更新，可接[模型架构与训练](../model_architecture_and_training/intro.md)。
- 想跟一个例子连续读，找[架构演进问题链](./walkthrough.md)。准备运行实验时，先看[环境 Quickstart](./quickstart.md)，再从[实验资产表](./experiment_assets.md)选 Notebook 或基准。
- 想查结构选择会影响哪些下游任务，可以打开[架构与下游验证对照图](../../docs/public/topic_discussion/llm_architecture_evolution/llm_architecture_evolution_knowledge_map.svg)。
