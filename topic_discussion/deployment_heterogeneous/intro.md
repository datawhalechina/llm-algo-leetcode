# 模型部署与异构执行（Model Deployment and Heterogeneous Execution）

部署从一份能被明确识别的模型产物开始。Task 0–3 依次覆盖后端、设备和多设备服务，Task 4–6 关注执行路径、版本回归、成本和交付条件。

## 学习路线

| 任务 | 要理解的问题 | 学习入口 |
| --- | --- | --- |
| Task 0 | 哪些文件、版本和输入输出条件共同定义一个可追溯的部署候选？ | [部署候选与交付约定](https://hugging-infra.datawhale.cc/learn/deployment-heterogeneous/task-0.html) |
| Task 1 | 同一候选在不同推理后端上为什么具有不同的加载条件和执行路径？ | [后端兼容与单机推理](https://hugging-infra.datawhale.cc/learn/deployment-heterogeneous/task-1.html) |
| Task 2 | 目标设备是否支持候选，输入、权重、缓存和输出在哪里搬运、驻留与同步？ | [设备能力与数据路径](https://hugging-infra.datawhale.cc/learn/deployment-heterogeneous/task-2.html) |
| Task 3 | 单实例不满足容量或服务目标时，应该复制、切分、分离阶段还是改变端—边—云放置？ | [多设备与分层服务](https://hugging-infra.datawhale.cc/learn/deployment-heterogeneous/task-3.html) |
| Task 4 | 怎样证明部署命中了预期路径，并在版本或环境变化后发现质量与性能回归？ | [可观测性与发布回归](https://hugging-infra.datawhale.cc/learn/deployment-heterogeneous/task-4.html) |
| Task 5 | 质量合格的候选是否同时满足容量、服务目标、成本和维护约束？ | [异构方案与成本](https://hugging-infra.datawhale.cc/learn/deployment-heterogeneous/task-5.html) |
| Task 6 | 哪个候选具备可执行配置、复测证据、降级路径和回滚条件，可以进入交付？ | [部署交付与回退条件](https://hugging-infra.datawhale.cc/learn/deployment-heterogeneous/task-6.html) |

## 按需查阅

[问题链](./walkthrough.md)串起正文中的机制。[判断手册](./casebook.md)按常见现象整理排查线索。[实验资产表](./experiment_assets.md)汇总运行环境、样本和结果位置。[实验准备](./quickstart.md)说明运行前的环境检查。

[异构部署路线图](../../docs/public/topic_discussion/deployment_heterogeneous/deployment_heterogeneous_roadmap.svg) · [异构部署知识图](../../docs/public/topic_discussion/deployment_heterogeneous/deployment_heterogeneous_knowledge_map.svg)。
