# Part 03: Triton Kernel Development | 第三部分：Triton 算子开发

<a id="part-overview-part-概览"></a>

Part 03 用 Triton 实现 Part 02 中的张量计算，并检验结果是否正确、实际耗时花在哪里。程序怎样划分工作、每个块怎样索引数据，是理解这些内核的共同基础。Attention、推理内核和调试集成可以按问题分别阅读。

<a id="part-asset-overview-part-资产总览"></a>
<a id="recommended-order-推荐顺序"></a>

## Learning Path | 学习路径

| 学习组 | 能解释什么 |
|:---|:---|
| [3.1 编程模型与数据布局](./3_1.md) | Program、索引、掩码和步长怎样决定数据访问。 |
| [3.2 常用算子与调优](./3_2.md) | 融合、归约和矩阵分块怎样改变数据搬运、计算与任务分配。 |
| [3.3 Attention 与序列计算](./3_3.md) | 行归约与矩阵分块怎样用于 Attention、变长序列与 KV 寻址。 |
| [3.4 量化与适配器内核](./3_4.md) | 权重、适配器与 KV 状态怎样进入推理计算，低比特表示对内核有什么要求。 |
| [3.5 调试、编译与集成](./3_5.md) | 内核怎样编译和排查，如何接入 PyTorch 并在组件中复测。 |

3.1 的索引和布局能帮助理解后续内核。3.5 的[图捕获与版本复用](./21_Torch_Compile_Graph_Reuse.ipynb)可独立在 CPU 上运行，[编译产物与执行](./18_Triton_Compilation_Artifacts_and_Execution.ipynb)关注设备端代码。Attention 与推理内核所需的归约、矩阵分块或量化基础因案例而异。

<a id="next-steps-后续衔接"></a>

## 与其他 Part 的关系

[Part 02](../02_PyTorch_Algorithms/intro.md)用 PyTorch 说明算子的计算语义，[Part 04](../04_CUDA_and_System_Optimization/intro.md)进一步解释 CUDA 的线程协作、运行时与系统开销。各 Part 解决不同层次的问题，实际项目按瓶颈选择实现。

## Environment Notes | 环境说明

- **真实 kernel 执行：** 需要 NVIDIA GPU、CUDA 可用的 PyTorch 与 Triton；创建和预检见[算子优化实验 Quickstart](../topic_discussion/operator_optimization/quickstart.md)。
- **CPU练习：** 21节独立观察真实FX图捕获与版本复用；其他页的CPU辅助逻辑按各页入口执行。CPU结果不代替GPU内核正确性或性能验证；GPU不可用时，目标kernel测试必须明确标记未运行。
