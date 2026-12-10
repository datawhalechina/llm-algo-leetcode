# 量化与压缩（Quantization and Compression）

显存主要花在模型权重、训练状态，还是推理的 KV Cache？权重、训练状态和 KV Cache 降低精度后的误差不同，实际能节省多少显存或时间也取决于设备与后端。

<a id="先学-task-0–1"></a>

## Task 0–1 · 量化基础

1. [Task 0 · 量化对象与目标](https://hugging-infra.datawhale.cc/learn/quantization-compression/task-0.html)。讨论量化对象、要节省的资源和可接受的误差。
2. [Task 1 · 数值表示与粒度](https://hugging-infra.datawhale.cc/learn/quantization-compression/task-1.html)。比较缩放因子、零点和共享粒度如何影响表示误差。

## 学习路线

Task 2 的校准方法用于估计数值范围。Task 3 讨论低显存下的模型微调，Task 4 讨论量化怎样减少推理中的显存占用或数据读取。

| 任务 | 解决什么问题 | 学习入口 |
|:---|:---|:---|
| Task 0 | 要量化的是哪一类数据，主要想省什么资源？ | [量化对象与目标](https://hugging-infra.datawhale.cc/learn/quantization-compression/task-0.html) |
| Task 1 | 为多少个数共用一组缩放参数，误差会怎样变？ | [数值表示与粒度](https://hugging-infra.datawhale.cc/learn/quantization-compression/task-1.html) |
| Task 2 | 用哪些样本确定量化范围，裁剪会带来什么误差？ | [校准范围、裁剪与误差验证](https://hugging-infra.datawhale.cc/learn/quantization-compression/task-2.html) |
| Task 3 | 显存受限时怎样微调，怎样让模型适应量化误差？ | [低比特适配与训练辅助量化](https://hugging-infra.datawhale.cc/learn/quantization-compression/task-3.html) |
| Task 4 | 推理时该降低权重、激活还是 KV Cache 的精度？ | [推理量化与位宽分配](https://hugging-infra.datawhale.cc/learn/quantization-compression/task-4.html) |
| Task 5 | 量化后的模型能否加载，后端实际走了哪条执行路径？ | [检查量化文件与实际运行精度](https://hugging-infra.datawhale.cc/learn/quantization-compression/task-5.html) |
| Task 6 | 质量、延迟和吞吐是否达到目标，省下了多少资源？ | [按工作负载作出决策](https://hugging-infra.datawhale.cc/learn/quantization-compression/task-6.html) |

## 按需查阅

- [量化问题链](./walkthrough.md)用一个例子展示量化前后的变化，[判断手册](./casebook.md)整理质量、加载和吞吐问题的常见原因。
- [实验准备](./quickstart.md)说明环境要求，[实验资产表](./experiment_assets.md)汇总 Notebook、模型和复现记录。
- [剪枝、蒸馏与结构稀疏](./07_pruning_distillation_and_structured_sparsity.md)介绍降低精度之外的模型压缩方法。[量化方法与验证对照图](../../docs/public/topic_discussion/quantization_compression/quantization_knowledge_map.svg)列出权重、激活和缓存各自适用的方法，以及如何验证误差和性能。
