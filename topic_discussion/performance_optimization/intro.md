# 性能优化（Performance Optimization）

训练步变慢、显存顶满、服务尾延迟升高，背后的原因可能完全不同。这条路线说明怎样定位时间和显存花在哪里，以及如何用相同条件判断一项改动是否有效。

## Task 0 · 建立可重复的基线

训练步与服务请求各有不同的计时边界。Task 0 用训练和推理两个练习说明怎样固定输入、目标指标和质量条件。

## 学习路线

时间分析关注等待发生在哪个阶段，显存分析关注哪些数据同时占着空间。两者给出的线索适用于不同的改动。

| 任务 | 解决什么问题 | 学习入口 |
|:---|:---|:---|
| Task 0 | 怎样复现问题，并让前后结果可以比较？ | [明确问题并建立基线](https://hugging-infra.datawhale.cc/learn/performance-optimization/task-0.html) |
| Task 1 | 时间等在哪里，峰值时有哪些对象同时占用显存？ | [定位耗时、等待与显存峰值](https://hugging-infra.datawhale.cc/learn/performance-optimization/task-1.html) |
| Task 2 | 测量指向计算、访存、通信还是 I/O，应该先改什么？ | [判断限制与选择改动](https://hugging-infra.datawhale.cc/learn/performance-optimization/task-2.html) |
| Task 3 | 怎样降低训练步耗时或显存，保持训练质量？ | [改善训练步骤与状态开销](https://hugging-infra.datawhale.cc/learn/performance-optimization/task-3.html) |
| Task 4 | 怎样改善推理延迟、吞吐或容量？ | [改善推理延迟、吞吐与容量](https://hugging-infra.datawhale.cc/learn/performance-optimization/task-4.html) |
| Task 5 | 改动是否真的在运行，单项收益能否复现？ | [验证单项改动的收益](https://hugging-infra.datawhale.cc/learn/performance-optimization/task-5.html) |
| Task 6 | 几项改动一起用时，能否比最好的单项做得更好？ | [组合策略与瓶颈转移](https://hugging-infra.datawhale.cc/learn/performance-optimization/task-6.html) |

## 按需查阅

- [测量与诊断方法](./methods/intro.md)说明如何看时间线、显存和重复测量的结果。[性能优化问题链](./walkthrough.md)把这些方法用于一次完整的性能比较。
- [实验环境与预检](./quickstart.md)说明软硬件要求，[测量资产表](./measurement_assets.md)列出实验和记录位置。[Part 05 的性能优化与回归项目](../../05_Integrated_Projects_and_Decisions/03_Performance_Optimization_Delivery/index.md)比较整个训练步在优化前后的变化。
- [性能问题与验证对照图](../../docs/public/topic_discussion/performance_optimization/performance_optimization_knowledge_map.svg)把常见瓶颈与相应的测量方法放在一起。
