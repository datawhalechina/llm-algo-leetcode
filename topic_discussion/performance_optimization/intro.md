# 性能优化（Performance Optimization）

训练步变慢、显存顶满、服务尾延迟升高，背后的原因可能完全不同。先复现现象、测清时间和显存花在哪里，再改一项并用同样的条件复测。

## Task 0 · 建立可重复的基线

先读[明确优化目标与比较条件](./01_performance_problem_and_benchmark.md)，选定能复现现象的输入、要改善的指标和必须守住的质量要求。

- **测训练**可做 [Part 02 · 73 训练性能分析](../../02_PyTorch_Algorithms/73_Training_Performance_Analysis.ipynb)，从固定的训练步记录分段时间与峰值显存。
- **测推理**可做 [Part 02 · 66 单卡推理测量基线](../../02_PyTorch_Algorithms/66_Inference_Performance_Comparison.ipynb)，从固定的请求记录首词元延迟和生成时间。

## 学习路线

已有基线时，按想查的问题进入对应任务。先找等待发生在什么阶段，或者哪些对象一起占着显存，再选择改动。

| 任务 | 解决什么问题 | 学习入口 |
|:---|:---|:---|
| Task 0 | 怎样复现问题，并让前后结果可以比较？ | [明确问题并建立基线](./01_performance_problem_and_benchmark.md) |
| Task 1 | 时间等在哪里，峰值时有哪些对象同时占用显存？ | [时间线与关键路径](./methods/03_time_breakdown_and_trace_reading.md) · [显存时间线与驻留](./methods/04_memory_timeline_and_residency.md) |
| Task 2 | 测量指向计算、访存、通信还是 I/O，应该先改什么？ | [资源约束与候选代价](./02_observability_and_profiling.md) · [计算、通信与 I/O](./05_compute_communication_and_io.md) |
| Task 3 | 怎样降低训练步耗时或显存，保持训练质量？ | [训练输入、状态与资源](./03_training_memory_ledger.md) |
| Task 4 | 怎样改善推理延迟、吞吐或容量？ | [推理延迟、吞吐与状态容量](./04_inference_memory_and_kv_cache.md) |
| Task 5 | 改动是否真的在运行，单项收益能否复现？ | [单项执行与验证](./06_cost_model_and_production_decision.md) |
| Task 6 | 几项改动一起用时，能否比最好的单项做得更好？ | [策略组合与瓶颈转移](./07_end_to_end_performance_engineering.md) |

## 按需查阅

- 需要补测量方法时，查[测量与诊断方法](./methods/intro.md)。想跟一个完整过程，读[性能优化问题链](./walkthrough.md)。
- 要运行实验，先看[实验环境与预检](./quickstart.md)，再用[测量资产表](./measurement_assets.md)找对应记录。要自行完成端到端对照，可做 [Part 05 的性能优化与回归项目](../../05_Integrated_Projects_and_Decisions/03_Performance_Optimization_Delivery/index.md)。
- 想查某类瓶颈该收集哪些证据，可以打开[性能问题与验证对照图](../../docs/public/topic_discussion/performance_optimization/performance_optimization_knowledge_map.svg)。
