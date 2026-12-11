# Part 01: Hardware, Math, and Systems | 第一部分：硬件、数学与系统

<a id="part-overview-part-概览"></a>

模型权重要占多少显存，一次前向要做多少计算，运行时间为什么还会受访存和通信影响？Part 01 用 CPU 上的计算器、推导和给定记录核对这些关系，为后续实现和测量建立基础。

## Learning Path | 学习路线

[01 数据类型与精度](./01_Data_Types_and_Precision.ipynb)解释每个数占多少字节，[02 参数量与 FLOPs](./02_LLM_Params_and_FLOPs.ipynb)把模型结构换算成存储与计算量，[03 GPU 架构与内存](./03_GPU_Architecture_and_Memory.ipynb)说明这些工作会落到哪些设备资源上。三节合起来提供常用估算方法。其余各组按问题独立阅读。

![Part 01 学习路线](../docs/public/01_Hardware_Math_and_Systems/part01_learning_route.svg)

## Group Overview | 六组学习入口

| 学习组 | 能解释什么 |
|:---|:---|
| [1A 数值与规模](./1A.md) | 精度、参数量和稀疏结构怎样影响存储与计算。 |
| [1B 单设备执行、内存与访存](./1B.md) | 工作集和 KV Cache 怎样占用显存，矩阵计算与访存怎样限制速度。 |
| [1C 通信、并行与容错](./1C.md) | 多卡怎样切分状态、交换数据和恢复训练。 |
| [1D 执行模型、异步调度与算子映射](./1D.md) | 工作怎样分配给主机、设备、线程、Warp、Block 和 Program。 |
| [1E 编译与后端](./1E.md) | 计算图、形状和算子融合怎样影响后端执行。 |
| [1F 硬件适配与系统约束](./1F.md) | 怎样在设备、软件支持、隔离和成本约束下比较候选。 |

## Topic Connections | 跨专题入口

[模型架构与训练](../topic_discussion/model_architecture_and_training/intro.md)用这些估算解释模型结构与训练状态。[性能优化的测量与诊断方法](../topic_discussion/performance_optimization/methods/intro.md)把容量、带宽和执行路径的假设转成可验证的问题。量化、算子和部署等方向见[专题总导读](../topic_discussion/intro.md)。

## Environment Notes | 环境说明

- **默认环境：** 使用 [`BASE-CPU`](../docs/guide.md#base-cpu) 运行资源账本与机制练习。
- **扩展实验：** 需要 GPU、编译工具链或多卡运行时的内容，按对应专题 Quickstart 准备环境。
