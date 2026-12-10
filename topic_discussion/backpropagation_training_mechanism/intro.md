# 反向传播与训练机制（Backpropagation and Training Mechanics）

一次训练更新涉及计算图、梯度和多种训练状态。Task 0–3 解释信号怎样从损失传到参数，Task 4–6 关注训练状态怎样占用显存，以及怎样验证重算或搬运的代价。

## 学习路线

| 任务 | 要理解的问题 | 学习入口 |
| --- | --- | --- |
| Task 0 | 参数如何经过前向传播、损失、反向传播和更新形成一次完整训练闭环？ | [一次训练更新](https://hugging-infra.datawhale.cc/learn/backpropagation-training-mechanism/task-0.html) |
| Task 1 | 自动求导如何沿计算图传播上游梯度，计算图在何处被保留、累积或切断？ | [计算图与梯度边界](https://hugging-infra.datawhale.cc/learn/backpropagation-training-mechanism/task-1.html) |
| Task 2 | 激活、损失、Attention 与残差路径分别依赖哪些前向状态？ | [Transformer 局部反向](https://hugging-infra.datawhale.cc/learn/backpropagation-training-mechanism/task-2.html) |
| Task 3 | 损失归约、微批次、混合精度与更新时钟如何共同决定一次有效更新？ | [损失归约与有效更新](https://hugging-infra.datawhale.cc/learn/backpropagation-training-mechanism/task-3.html) |
| Task 4 | 参数、梯度、优化器状态、激活和工作区在何时产生、驻留、消费与释放？ | [训练状态与显存峰值](https://hugging-infra.datawhale.cc/learn/backpropagation-training-mechanism/task-4.html) |
| Task 5 | 激活检查点和卸载分别改变什么状态，代价由计算还是传输承担？ | [激活重算与卸载](https://hugging-infra.datawhale.cc/learn/backpropagation-training-mechanism/task-5.html) |
| Task 6 | 梯度和更新语义成立后，如何判断候选策略既正确又值得采用？ | [正确性与性能验证](https://hugging-infra.datawhale.cc/learn/backpropagation-training-mechanism/task-6.html) |

## 按需查阅

[问题链](./walkthrough.md)串起正文中的机制。[判断手册](./casebook.md)按常见现象整理排查线索。[实验资产表](./experiment_assets.md)汇总运行环境、样本和结果位置。[实验准备](./quickstart.md)说明运行前的环境检查。

[训练机制路线图](../../docs/public/topic_discussion/backpropagation_training_mechanism/backprop_training_roadmap.svg) · [梯度与训练状态知识图](../../docs/public/topic_discussion/backpropagation_training_mechanism/backprop_training_knowledge_map.svg)。
