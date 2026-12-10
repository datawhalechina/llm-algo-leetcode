# 智能体基础设施（Agent Infrastructure）

一个智能体任务可能包含多次推理、工具调用和环境反馈。Task 0–2 解释如何记录和复现执行链，Task 3–6 聚焦状态恢复、任务评测、工具协议和 Agentic RL。

## 学习路线

| 任务 | 要理解的问题 | 学习入口 |
| --- | --- | --- |
| Task 0 | 单次推理怎样演化为多步任务执行？ | [智能体请求与执行链](https://hugging-infra.datawhale.cc/learn/agent/task-0.html) |
| Task 1 | 包含工具调用和环境反馈的轨迹怎样通过验证后进入数据版本？ | [工具轨迹与数据验证](https://hugging-infra.datawhale.cc/learn/agent/task-1.html) |
| Task 2 | 工具执行怎样隔离资源并产生可复现反馈？ | [沙盒与可复现环境](https://hugging-infra.datawhale.cc/learn/agent/task-2.html) |
| Task 3 | 多阶段、可失败任务怎样调度和复用状态？ | [多步调度与状态恢复](https://hugging-infra.datawhale.cc/learn/agent/task-3.html) |
| Task 4 | 完成率、工具正确性、轨迹质量、延迟与成本怎样对应同一次任务？ | [任务质量、可靠性与成本](https://hugging-infra.datawhale.cc/learn/agent/task-4.html) |
| Task 5 | 工具能力、协作方式和运行约束怎样决定编排方案？ | [工具协议与编排选择](https://hugging-infra.datawhale.cc/learn/agent/task-5.html) |
| Task 6 | 数据、沙盒、轨迹采样、奖励和评估怎样形成可恢复的训练闭环？ | [Agentic RL 与任务交付](https://hugging-infra.datawhale.cc/learn/agent/task-6.html) |

## 按需查阅

[问题链](./walkthrough.md)串起正文中的机制。[判断手册](./casebook.md)按常见现象整理排查线索。[实验资产表](./experiment_assets.md)汇总运行环境、样本和结果位置。

[智能体基础设施路线图](../../docs/public/topic_discussion/agent/agent_infrastructure_roadmap.svg) · [智能体基础设施知识图](../../docs/public/topic_discussion/agent/agent_infrastructure_knowledge_map.svg)。
