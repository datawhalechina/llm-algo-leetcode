# 量化与压缩（Quantization and Compression）

显存主要花在模型权重、训练状态，还是推理的 KV Cache？先弄清要压哪一块，再看降低精度会带来多少误差，以及目标设备能不能把它转化为实际收益。

## 先学 Task 0–1

1. [Task 0 · 量化对象与目标](https://hugging-infra.datawhale.cc/learn/quantization-compression/task-0.html)。讨论量化对象、要节省的资源和可接受的误差。
2. [Task 1 · 数值表示与粒度](https://hugging-infra.datawhale.cc/learn/quantization-compression/task-1.html)。比较缩放因子、零点和共享粒度如何影响表示误差。

## 学习路线

想在显存受限时微调模型，可从 Task 3 的训练分支切入。想让模型推理时少占显存或少读数据，可进入 Task 4。需要估计量化范围时，看 Task 2 的校准方法。

| 任务 | 解决什么问题 | 学习入口 |
|:---|:---|:---|
| Task 0 | 要量化的是哪一类数据，主要想省什么资源？ | [量化对象与目标](https://hugging-infra.datawhale.cc/learn/quantization-compression/task-0.html) |
| Task 1 | 为多少个数共用一组缩放参数，误差会怎样变？ | [数值表示与粒度](https://hugging-infra.datawhale.cc/learn/quantization-compression/task-1.html) |
| Task 2 | 用哪些样本确定量化范围，裁剪会带来什么误差？ | [校准范围、裁剪与误差验证](https://hugging-infra.datawhale.cc/learn/quantization-compression/task-2.html) |
| Task 3 | 显存受限时怎样微调，怎样让模型适应量化误差？ | [低比特适配与训练辅助量化](https://hugging-infra.datawhale.cc/learn/quantization-compression/task-3.html) |
| Task 4 | 推理时该降低权重、激活还是 KV Cache 的精度？ | [推理量化与位宽分配](https://hugging-infra.datawhale.cc/learn/quantization-compression/task-4.html) |
| Task 5 | 量化后的模型能否加载，后端实际走了哪条执行路径？ | [量化产物与执行路径验证](https://hugging-infra.datawhale.cc/learn/quantization-compression/task-5.html) |
| Task 6 | 质量、延迟和吞吐是否达到目标，省下了多少资源？ | [按工作负载作出决策](https://hugging-infra.datawhale.cc/learn/quantization-compression/task-6.html) |

## 按需查阅

- 想跟一个例子看量化前后的变化，读[量化问题链](./walkthrough.md)。已有质量、加载或吞吐问题时，查[判断手册](./casebook.md)。
- 跑实验前先看[环境 Quickstart](./quickstart.md)，再从[实验资产表](./experiment_assets.md)找 Notebook、模型和复现记录。
- 想比较[剪枝、蒸馏与结构稀疏](./07_pruning_distillation_and_structured_sparsity.md)，可以按需了解其他压缩方法。已有量化对象时，可打开[对象、机制与验证对照图](../../docs/public/topic_discussion/quantization_compression/quantization_knowledge_map.svg)按行查阅。
