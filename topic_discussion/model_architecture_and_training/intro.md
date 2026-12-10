# 模型架构与训练（Model Architecture and Training）

模型先把输入变成预测，训练再用预测和目标之间的差距更新参数。沿着同一批词元走一遍，就能看到模型结构如何影响前向计算、反向传播和显存。

<a id="task-0-forward-and-loss"></a>

## Task 0 · 从前向走到损失

这一步连接两个专题：架构演进说明解码器如何得到预测，训练问题链说明哪些预测位置进入损失。

## 学习路线

对注意力、专家或模型怎样记住历史感兴趣，可以按需选读 Task 1–3。已经看懂普通解码器的前向时，可以直接进入 Task 4，看损失怎样沿计算图传回去。

| 任务 | 解决什么问题 | 学习入口 |
|:---|:---|:---|
| Task 0 | 模型怎样得到预测，预测怎样变成损失？ | [从前向走到损失](https://hugging-infra.datawhale.cc/learn/model-architecture-and-training/task-0.html) |
| Task 1 | 注意力怎样读取历史，哪些位置可以参与？ | [注意力、位置与历史读取](https://hugging-infra.datawhale.cc/learn/model-architecture-and-training/task-1.html) |
| Task 2 | 哪些参数参与每个词元的计算，专家机制又怎样改变它？ | [前馈网络与稀疏专家](https://hugging-infra.datawhale.cc/learn/model-architecture-and-training/task-2.html) |
| Task 3 | 把历史压进递推状态后，模型还能读出什么？ | [递推状态与混合记忆](https://hugging-infra.datawhale.cc/learn/model-architecture-and-training/task-3.html) |
| Task 4 | 梯度沿哪些依赖传回，需要保留哪些前向结果？ | [计算图与局部反向](https://hugging-infra.datawhale.cc/learn/model-architecture-and-training/task-4.html) |
| Task 5 | 多个微批次的梯度怎样合成一次参数更新？ | [损失归约、梯度累积与参数更新](https://hugging-infra.datawhale.cc/learn/model-architecture-and-training/task-5.html) |
| Task 6 | 重算和卸载能省多少显存，要多付出多少计算或搬运？ | [训练状态、重算与卸载](https://hugging-infra.datawhale.cc/learn/model-architecture-and-training/task-6.html) |

## 按需查阅

- 想比较不同架构，查[模型架构演进的实验资产表](../llm_architecture_evolution/experiment_assets.md)。想验证梯度、更新或显存，查[反向传播与训练机制的实验资产表](../backpropagation_training_mechanism/experiment_assets.md)。
- 想比较结构变体对模型质量的影响，先固定数据、训练预算和评测条件。只改重算或卸载时，可按[训练正确性与性能证据](../backpropagation_training_mechanism/06_correctness_and_performance_evidence.md)先核对梯度和更新，再测时间与显存。
