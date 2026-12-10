# 数据工程与模型评测（Data Engineering and Model Evaluation）

同一批原始记录可以用于训练、检索或评测，每种用途对数据的要求不同。Task 0–4 从用途走到采集、清洗、混合和验证，Task 5 按用途列出接口，Task 6 回到版本变化与评测结果。

## 学习路线

| 任务 | 要理解的问题 | 学习入口 |
| --- | --- | --- |
| Task 0 | 当前要准备什么数据，或检查模型的哪种能力？ | [数据用途与评测目标](https://hugging-infra.datawhale.cc/learn/data-engineering/task-0.html) |
| Task 1 | 异构文件怎样变成保留来源和失败状态的统一记录？ | [采集、解析与来源](https://hugging-infra.datawhale.cc/learn/data-engineering/task-1.html) |
| Task 2 | 怎样保留有效内容，并隔离训练与最终测试的关联样本？ | [清洗、去重与评测隔离](https://hugging-infra.datawhale.cc/learn/data-engineering/task-2.html) |
| Task 3 | 各类任务、实际样本与词元数量怎样影响训练和测试？ | [数据混合与长度组织](https://hugging-infra.datawhale.cc/learn/data-engineering/task-3.html) |
| Task 4 | 示范、反馈与实际执行记录怎样得到可信的检查结果？ | [示范、合成与轨迹验证](https://hugging-infra.datawhale.cc/learn/data-engineering/task-4.html) |
| Task 5 | 处理后的记录怎样进入所选任务？ | [训练、检索与评测的输入](https://hugging-infra.datawhale.cc/learn/data-engineering/task-5.html) |
| Task 6 | 改变数据或模型后，是否值得保留这次变化？ | [版本变更与回归验证](https://hugging-infra.datawhale.cc/learn/data-engineering/task-6.html) |

## 按需查阅

[问题链](./walkthrough.md)串起正文中的机制。[判断手册](./casebook.md)按常见现象整理排查线索。[实验资产表](./experiment_assets.md)汇总运行环境、样本和结果位置。

[发展历史与趋势](./extension.md)用一则客服答错旧政策的例子，说明数据准备和模型评测怎样影响训练、上线与后续改进。

[数据工程与评测路线图](../../docs/public/topic_discussion/data_engineering/data_engineering_roadmap.svg) · [数据工程与评测知识图](../../docs/public/topic_discussion/data_engineering/data_engineering_knowledge_map.svg)。
