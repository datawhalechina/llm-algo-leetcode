# 推理优化（Inference Optimization）

为什么长输入会拖慢首个词元，重复前缀值得缓存，而并发增加后请求却可能排得更久？这条路线从一次请求的测量基线出发，追踪计算、生成、缓存和调度，最后用同一组负载复测优化是否有效。

## 学习路线

第一次学习，从 Task 0 建立基线。已有测量结果时，按当前瓶颈选择任务，最后用 Task 6 核对质量、延迟、吞吐和资源开销。

| 任务 | 解决什么问题 | 学习入口 |
|:---|:---|:---|
| Task 0 | 怎样记录一次请求的工作量、等待和生成时间？ | [请求链路与测量基线](https://hugging-infra.datawhale.cc/learn/inference-optimization/task-0.html) |
| Task 1 | 怎样减少一次前向的计算、读写与提交成本？ | [模型前向与计算执行](https://hugging-infra.datawhale.cc/learn/inference-optimization/task-1.html) |
| Task 2 | 怎样加快生成并验证候选词元？ | [解码与投机验证](https://hugging-infra.datawhale.cc/learn/inference-optimization/task-2.html) |
| Task 3 | 怎样管理增长的 KV Cache，并复用已有前缀？ | [KV Cache 复用](https://hugging-infra.datawhale.cc/learn/inference-optimization/task-3.html) |
| Task 4 | 怎样给请求组批，并分配预填充与解码的执行预算？ | [连续批处理与调度](https://hugging-infra.datawhale.cc/learn/inference-optimization/task-4.html) |
| Task 5 | 权重、激活和 KV 分别在什么条件下适合降精度？ | [低精度推理](https://hugging-infra.datawhale.cc/learn/inference-optimization/task-5.html) |
| Task 6 | 组合方案能否满足目标负载的质量、延迟和资源门槛？ | [端到端复测与决策](https://hugging-infra.datawhale.cc/learn/inference-optimization/task-6.html) |

## 动手验证

各任务页提供对应的 Notebook、教学引擎或基准入口。准备实验环境时先看 [Quickstart](./quickstart.md)，按[实验资产表](./experiment_assets.md)核对可运行内容与验证状态。想跟踪一条完整请求，可从[问题链与图册](./walkthrough.md)进入。

## 按需扩展

- 还不熟悉模型计算和显存构成时，先看 [Part 01 的参数量与算力](../../01_Hardware_Math_and_Systems/02_LLM_Params_and_FLOPs.md)和 [KV Cache 与显存增长](../../01_Hardware_Math_and_Systems/11_KV_Cache_and_Memory_Growth.md)。
- 已看到延迟或吞吐变化、还没定位原因时，参考[性能分析方法](../performance_optimization/methods/intro.md)。确认瓶颈在内核后，再进入[算子优化](../operator_optimization/intro.md)。
- 单实例容量、吞吐或可靠性达到瓶颈时，读[分布式推理与并行扩展](./08_distributed_inference_and_parallelism.md)，比较扩副本与切分模型。
