# 算子优化（Operator Optimization）

同样做一次计算，为什么换成 Triton 或 CUDA 以后有时反而更慢？先核对两种实现的输出，再分清时间花在计算、数据搬运还是任务提交上。

## Task 0 · 做一次向量加法对照

先读[优化对象与比较基线](./01_optimization_targets_and_baselines.md)，再做 [Part 03 · 01 Triton 向量加法](../../03_Triton_Kernels/01_Triton_Vector_Addition.ipynb)。用相同输入比较 PyTorch 和 Triton，特意检查长度不是块大小整数倍的情况。输出对齐后，可选做计时，记录计时窗口包含哪些操作。

## 学习路线

已定位到中间张量写回，先看图编译和融合。内核本身占主要时间时，看布局、归约与分块。若时间主要花在传输和调用间隙，直接看 Task 5 的运行时方法。

| 任务 | 解决什么问题 | 学习入口 |
|:---|:---|:---|
| Task 0 | 怎样核对相同输入的输出，并在同一范围内计时？ | [向量加法与比较基线](https://hugging-infra.datawhale.cc/learn/operator-optimization/task-0.html) |
| Task 1 | 编译器能合并哪些工作，输入变了还能复用吗？ | [图编译与融合](./02_graph_compilation_and_fusion.md) |
| Task 2 | 布局和归约怎样改变内存访问？ | [内核语义与访存](./03_kernel_semantics_and_memory.md) |
| Task 3 | 矩阵和注意力计算怎样复用数据块、减少写回？ | [矩阵与注意力的数据路径](./04_attention_and_inference_data_paths.md) |
| Task 4 | 配置变了，怎样核对实际运行的代码并解释快慢？ | [测量与自动调优](./05_measurement_profiling_and_autotuning.md) |
| Task 5 | 传输、提交和缓冲复用怎样影响等待与显存？ | [CUDA 执行与运行时约束](./06_cuda_execution_and_runtime_constraints.md) |
| Task 6 | 内核局部变快以后，接回组件能省多少时间？ | [集成、基准与采用判断](./07_integration_benchmarking_and_adoption.md) |

## 按需查阅

- 想看一个算子从定位到复测的过程，读[算子优化问题链](./walkthrough.md)。遇到错误或性能回退，查[判断手册](./casebook.md)。
- 要运行练习，先看[环境 Quickstart](./quickstart.md)，再从[实验资产表](./experiment_assets.md)找对应 Notebook。要做独立的组件对照，可以进入 [Part 05 的算子优化交付项目](../../05_Integrated_Projects_and_Decisions/05_Operator_Optimization_Delivery/index.md)。
- 想查某种计算该补哪些原理，可以打开[算子机制与验证对照图](../../docs/public/topic_discussion/operator_optimization/operator_optimization_knowledge_map.svg)。想对照几种融合方式，可以看[融合图解](../../docs/public/topic_discussion/operator_optimization/operator_fusion_theme.svg)。
