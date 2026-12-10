# 通信与并行（Communication and Parallelism）

模型、训练状态或请求分到多个设备后，设备之间需要交换数据。Task 0–4 说明不同方案切分什么、通信发生在哪里，Task 5–6 讨论怎样测量等待和判断扩展收益。

## 学习路线

| 任务 | 要理解的问题 | 学习入口 |
| --- | --- | --- |
| Task 0 | 单设备约束怎样决定切分对象与拓扑放置？ | [切分对象与设备拓扑](https://hugging-infra.datawhale.cc/learn/communication-parallelism/task-0.html) |
| Task 1 | 局部计算结果怎样通过集合通信形成一致更新？ | [数据并行与一致更新](https://hugging-infra.datawhale.cc/learn/communication-parallelism/task-1.html) |
| Task 2 | 训练状态从复制变为分片时，容量与通信成本怎样变化？ | [训练状态分片](https://hugging-infra.datawhale.cc/learn/communication-parallelism/task-2.html) |
| Task 3 | 层、张量和序列切分怎样组织成可执行的设备网格？ | [模型内部切分与设备网格](https://hugging-infra.datawhale.cc/learn/communication-parallelism/task-3.html) |
| Task 4 | token 或请求分配不均时，哪些设备或副本会拖慢整体？ | [专家并行与副本路由](https://hugging-infra.datawhale.cc/learn/communication-parallelism/task-4.html) |
| Task 5 | 通信调用怎样进入关键路径，哪些部分能被计算覆盖？ | [通信剖析与计算重叠](https://hugging-infra.datawhale.cc/learn/communication-parallelism/task-5.html) |
| Task 6 | 组合候选在什么容量、拓扑、恢复和收益证据下值得采用？ | [比较多种并行组合](https://hugging-infra.datawhale.cc/learn/communication-parallelism/task-6.html) |

## 按需查阅

[问题链](./walkthrough.md)串起正文中的机制。[判断手册](./casebook.md)按常见现象整理排查线索。[实验资产表](./experiment_assets.md)汇总运行环境、样本和结果位置。[实验准备](./quickstart.md)说明运行前的环境检查。

[通信与并行路线图](../../docs/public/topic_discussion/communication_parallelism/communication_parallel_roadmap.svg) · [通信与并行知识图](../../docs/public/topic_discussion/communication_parallelism/communication_parallel_knowledge_map.svg)。
