# 后训练优化（Post-Training Optimization）

模型总在同一类题上答错，或者明明答对了却总是不按要求输出，下一步该改提示、接工具，还是训练模型？这条路线从失败样本出发，帮你选训练方法，再用独立评测判断改动是否有效。

<a id="task-0-readiness"></a>

## Task 0 · 先判断要不要训练

1. 用同一批样本复测失败。跟着[问题链里的例子](./walkthrough.md#stage-selection)，区分格式不对、缺少外部信息和任务做不对。
2. 做 [Part 02 · 33 后训练准入练习](../../02_PyTorch_Algorithms/33_Fine_Tuning_Readiness.ipynb)，比较提示、检索、工具和参数更新。能通过前三种办法解决，就用同一批样本复测效果。
3. 如果需要训练，先看手头有什么反馈。有参考答案或示范，从 Task 1 的监督微调（SFT）开始；有可比较的回答或可评分的结果，可以分别看 Task 3 和 Task 4。选择 SFT 时，可用[第 04 章的基线与升级条件](./04_end_to_end_experiment.md#sft-upgrade-conditions)判断什么时候可以结束这一轮训练。

## 学习路线

按手头的数据和反馈选路。SFT 从示范学怎么回答，离线偏好优化利用已有的回答反馈，在线优化则让当前模型生成新答案，再用奖励评分。

| 任务 | 解决什么问题 | 学习入口 |
|:---|:---|:---|
| Task 0 | 要改变模型行为，必须训练吗？ | [先判断要不要训练](#task-0-readiness) |
| Task 1 | 有了示范答案，哪些词元应该计入损失？ | [SFT 数据与监督位置](./01_sft_data_and_loss.md) |
| Task 2 | 在显存预算内该更新哪些参数，怎样确认它们确实更新了？ | [LoRA 与训练对象](./02_lora_peft_design.md) → [训练控制](./03_training_control.md) |
| Task 3 | 怎样用已有的回答偏好改善输出？ | [DPO、KTO 与离线反馈](./05_dpo_and_preference_optimization.md) |
| Task 4 | 模型生成了新答案，怎样用奖励指导下一轮更新？ | [奖励信号与 PPO](./06_rlhf_and_ppo_system_cost.md) · [组内奖励与 GRPO](./07_grpo_and_groupwise_alignment.md) |
| Task 5 | 多轮交互的记录怎样进入训练，中断后怎样恢复？ | [轨迹生命周期](./08_trajectory_lifecycle_and_environment_interaction.md) → [在线训练与执行系统](./09_rl_execution_system_and_efficiency.md) |
| Task 6 | 新模型在哪些任务上变好了，有没有丢掉原有能力？ | [独立评测与采用决策](./10_evaluation_and_adoption_decision.md) |

## 按需查阅

- 想跟一个例子走完整条路线，读[后训练问题链](./walkthrough.md)。已有结果却不知道哪里出了问题，查[判断手册](./casebook.md)。
- 准备运行实验时，先看[环境 Quickstart](./quickstart.md)，再从[实验资产表](./experiment_assets.md)找对应的 Notebook、项目和复现记录。
- 想把教师能力迁移到更小的模型，可以走[学生蒸馏分支](../../02_PyTorch_Algorithms/DISTILL-OPD_On_Policy_Distillation_and_GKD.ipynb)。想独立跑一遍 SFT、LoRA 和 DPO 对照，可以做 [Part 05 的 MiniMind 后训练项目](../../05_Integrated_Projects_and_Decisions/02_Post_Training_Delivery/index.md)。
- 想对照各方法用什么数据、最后怎么评测，可以打开[训练信号与评测对照图](../../docs/public/topic_discussion/post_training_optimization/post_training_knowledge_map.svg)按行查阅。
