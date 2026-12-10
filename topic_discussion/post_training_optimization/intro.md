# 后训练优化（Post-Training Optimization）

模型总在同一类题上答错，或者明明答对了却总是不按要求输出，下一步该改提示、接工具，还是训练模型？这条路线从失败样本出发，帮你选训练方法，再用独立评测判断改动是否有效。

<a id="task-0-readiness"></a>

## Task 0 · 先判断要不要训练

Task 0 从一组可复现的失败出发，比较改提示、补检索、接工具和更新参数。[目标诊断与阶段准入](https://hugging-infra.datawhale.cc/learn/post-training-optimization/task-0.html)把示例、练习和不同反馈条件下的入口放在一起。

## 学习路线

按手头的数据和反馈选路。SFT 从示范学怎么回答，离线偏好优化利用已有的回答反馈，在线优化则让当前模型生成新答案，再用奖励评分。

| 任务 | 解决什么问题 | 学习入口 |
|:---|:---|:---|
| Task 0 | 要改变模型行为，必须训练吗？ | [目标诊断与阶段准入](https://hugging-infra.datawhale.cc/learn/post-training-optimization/task-0.html) |
| Task 1 | 有了示范答案，哪些词元应该计入损失？ | [数据准备与监督目标](https://hugging-infra.datawhale.cc/learn/post-training-optimization/task-1.html) |
| Task 2 | 在显存预算内该更新哪些参数，怎样确认它们确实更新了？ | [参数适配与训练控制](https://hugging-infra.datawhale.cc/learn/post-training-optimization/task-2.html) |
| Task 3 | 怎样用已有的回答偏好改善输出？ | [偏好数据与离线优化](https://hugging-infra.datawhale.cc/learn/post-training-optimization/task-3.html) |
| Task 4 | 模型生成了新答案，怎样用奖励指导下一轮更新？ | [奖励与在线策略更新](https://hugging-infra.datawhale.cc/learn/post-training-optimization/task-4.html) |
| Task 5 | 多轮交互的记录怎样进入训练，中断后怎样恢复？ | [轨迹、执行与恢复](https://hugging-infra.datawhale.cc/learn/post-training-optimization/task-5.html) |
| Task 6 | 新模型在哪些任务上变好了，有没有丢掉原有能力？ | [独立评测与采用决策](https://hugging-infra.datawhale.cc/learn/post-training-optimization/task-6.html) |

## 按需查阅

- 想跟一个例子走完整条路线，读[后训练问题链](./walkthrough.md)。已有结果却不知道哪里出了问题，查[判断手册](./casebook.md)。
- 准备运行实验时，先看[环境 Quickstart](./quickstart.md)，再从[实验资产表](./experiment_assets.md)找对应的 Notebook、项目和复现记录。
- 想把教师能力迁移到更小的模型，可以走[学生蒸馏分支](../../02_PyTorch_Algorithms/DISTILL-OPD_On_Policy_Distillation_and_GKD.ipynb)。想独立跑一遍 SFT、LoRA 和 DPO 对照，可以做 [Part 05 的 MiniMind 后训练项目](../../05_Integrated_Projects_and_Decisions/02_Post_Training_Delivery/index.md)。
- 想对照各方法用什么数据、最后怎么评测，可以打开[训练信号与评测对照图](../../docs/public/topic_discussion/post_training_optimization/post_training_knowledge_map.svg)按行查阅。
