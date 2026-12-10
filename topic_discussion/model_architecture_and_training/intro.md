# 模型架构与训练（Model Architecture and Training）

模型先把输入变成预测，训练再用预测和目标之间的差距更新参数。沿着同一批词元走一遍，就能看到模型结构如何影响前向计算、反向传播和显存。

<a id="task-0-forward-and-loss"></a>

## Task 0 · 从前向走到损失

1. 读模型架构演进的 [01 解码器主干](../llm_architecture_evolution/01_transformer_decoder.md)，找出输入、隐状态和词表分数。
2. 在[从模型结构到一次训练更新](./walkthrough.md)里继续跟踪同一批序列，看看哪些预测位置有目标、哪些位置参与损失。
3. 想动手核对，做 [Part 00 · 12 最小训练接口](../../00_Prerequisites/12_PyTorch_Minimal_Training_Interface.ipynb)，跟踪输出、损失和参数变化。

## 学习路线

对注意力、专家或模型怎样记住历史感兴趣，可以按需选读 Task 1–3。已经看懂普通解码器的前向时，可以直接进入 Task 4，看损失怎样沿计算图传回去。

| 任务 | 解决什么问题 | 学习入口 |
|:---|:---|:---|
| Task 0 | 模型怎样得到预测，预测怎样变成损失？ | [从前向走到损失](#task-0-forward-and-loss) |
| Task 1 | 注意力怎样读取历史，哪些位置可以参与？ | [注意力表示](../llm_architecture_evolution/04_attention_evolution.md) |
| Task 2 | 哪些参数参与每个词元的计算，专家机制又怎样改变它？ | [前馈网络](../llm_architecture_evolution/07_mlp_ffn_evolution.md) · [MoE](../llm_architecture_evolution/09_moe_sparsity_evolution.md) |
| Task 3 | 把历史压进递推状态后，模型还能读出什么？ | [线性注意力、SSM 与混合记忆](../llm_architecture_evolution/10_linear_attention_ssm_and_hybrid.md) |
| Task 4 | 梯度沿哪些依赖传回，需要保留哪些前向结果？ | [自动求导与 Transformer 反向](../backpropagation_training_mechanism/02_autograd_and_transformer_backward.md) |
| Task 5 | 多个微批次的梯度怎样合成一次参数更新？ | [损失归约与有效更新](../backpropagation_training_mechanism/03_loss_reduction_gradient_accumulation_effective_update.md) |
| Task 6 | 重算和卸载能省多少显存，要多付出多少计算或搬运？ | [检查点与卸载](../backpropagation_training_mechanism/05_checkpointing_and_offload.md) |

## 按需查阅

- 想比较不同架构，查[模型架构演进的实验资产表](../llm_architecture_evolution/experiment_assets.md)。想验证梯度、更新或显存，查[反向传播与训练机制的实验资产表](../backpropagation_training_mechanism/experiment_assets.md)。
- 想比较结构变体对模型质量的影响，先固定数据、训练预算和评测条件。只改重算或卸载时，可按[训练正确性与性能证据](../backpropagation_training_mechanism/06_correctness_and_performance_evidence.md)先核对梯度和更新，再测时间与显存。
