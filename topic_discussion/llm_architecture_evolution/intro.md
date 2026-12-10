# 大模型架构演进（LLM Architecture Evolution）

一个词元进模型后，怎样一步步变成下一词元的预测？解码器的前向计算提供共同例子，各任务比较模型读取历史、更新状态和分配计算的不同方式。

<a id="task-0-decoder-roadmap"></a>

## Task 0 · 解码器与架构基线

三篇正文把解码器主干、输入表示和 Transformer 块的残差更新连起来。[解码器与架构基线](https://hugging-infra.datawhale.cc/learn/llm-architecture-evolution/task-0.html)列了阅读顺序和对应的 LLaMA3 Block 练习。

## 学习路线

Task 1 讨论注意力怎样保存解码缓存，适合对照不同模型的缓存大小。Task 3 讨论模型能读取多远的历史，以及位置编码和访问范围怎样影响计算。

| 任务 | 解决什么问题 | 学习入口 |
|:---|:---|:---|
| Task 0 | 输入怎样经过解码器，形成下一词元的预测？ | [解码器与架构基线](https://hugging-infra.datawhale.cc/learn/llm-architecture-evolution/task-0.html) |
| Task 1 | 查询头怎样共享 KV，历史状态要占多少显存？ | [注意力表示与 KV 压缩](https://hugging-infra.datawhale.cc/learn/llm-architecture-evolution/task-1.html) |
| Task 2 | 归一化放在哪里，前馈网络怎样处理隐状态？ | [归一化与前馈网络](https://hugging-infra.datawhale.cc/learn/llm-architecture-evolution/task-2.html) |
| Task 3 | 位置怎样进入注意力，模型能读到哪些历史词元？ | [位置、访问范围与长上下文](https://hugging-infra.datawhale.cc/learn/llm-architecture-evolution/task-3.html) |
| Task 4 | 能否增加总参数量，同时控制每个词元的计算量？ | [MoE 与稀疏容量](https://hugging-infra.datawhale.cc/learn/llm-architecture-evolution/task-4.html) |
| Task 5 | 把历史压进递推状态后，模型还能保留和读取什么？ | [递推状态与混合记忆](https://hugging-infra.datawhale.cc/learn/llm-architecture-evolution/task-5.html) |
| Task 6 | 怎样从配置和模块树核对模型实际采用的结构？ | [核对并比较模型架构](https://hugging-infra.datawhale.cc/learn/llm-architecture-evolution/task-6.html) |

## 按需查阅

- [Part 02 · 00 PyTorch 热身](../../02_PyTorch_Algorithms/00_PyTorch_Warmup.ipynb)包含张量形状和基础运算的练习。[模型架构与训练](../model_architecture_and_training/intro.md)解释前向预测怎样进入损失和参数更新。
- [架构演进问题链](./walkthrough.md)用一个例子串起各部分。[实验准备](./quickstart.md)说明环境要求，[实验资产表](./experiment_assets.md)列出 Notebook、基准和运行条件。
- [架构与实验对照图](../../docs/public/topic_discussion/llm_architecture_evolution/llm_architecture_evolution_knowledge_map.svg)列出不同结构如何影响缓存、计算和后续实验。
