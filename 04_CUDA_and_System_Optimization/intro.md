# Part 04: CUDA C++ and System Optimization | 第四部分：CUDA C++ 与系统优化

<a id="part-overview-part-概览"></a>

同一个张量计算，线程分工和数据复用决定内核内的开销，任务提交和状态放置影响内核之间及设备之间的等待。Part 04 从 CUDA C++ 内核延伸到运行时和分布式训练，再按具体负载比较实现与硬件成本。

![按内核、运行时与分布式问题选择入口](../docs/public/04_CUDA_and_System_Optimization/part04_learning_routes.svg)

<a id="part-asset-overview-part-资产总览"></a>
<a id="recommended-order-推荐顺序"></a>

## Learning Path | 学习路径

| 学习组 | 能解释什么 |
|:---|:---|
| [4.1 执行、访存与资源](./4_1.md) | 线程地址、Warp 协作和每块资源怎样影响执行。 |
| [4.2 分块与数据复用](./4_2.md) | 线程和共享内存怎样实现分块复用，以及搬运和计算怎样交错。 |
| [4.3 运行时与显存](./4_3.md) | 流依赖、CUDA Graph 重放和分配器怎样影响等待与显存。 |
| [4.4 分布式训练系统](./4_4.md) | rank 间交换什么，通信、分片和卸载会增加哪些开销。 |
| [4.5 实现与硬件选型](./4_5.md) | 候选实现怎样在相同负载下比较完整调用、容量和成本。 |

4.1 的地址和协作模型为 4.2 提供基础。运行时和分布式是独立分支，可以直接按问题查阅。

<a id="prerequisites-按需前置"></a>
<a id="next-steps-后续衔接"></a>

## 前置概念与后续实验

Part 01 的 [CUDA 执行模型](../01_Hardware_Math_and_Systems/15_CUDA_Execution_Model.ipynb)区分 Grid、Block、Warp 和 SM，[Triton Block 模型](../01_Hardware_Math_and_Systems/18_Triton_Block_Model.ipynb)解释逻辑块与执行资源的关系，[GPU 架构与设备能力](../01_Hardware_Math_and_Systems/03_GPU_Architecture_and_Memory.ipynb)用于对照不同设备的能力。

[Part 03](../03_Triton_Kernels/intro.md)提供同类计算的 Triton 实现，[算子优化](../topic_discussion/operator_optimization/intro.md)串起内核与运行时实验，[通信与并行](../topic_discussion/communication_parallelism/intro.md)展开多设备问题。[Part 05 综合项目](../05_Integrated_Projects_and_Decisions/intro.md)在独立负载下重新测量，检验局部改进能否带来完整调用的收益。

## Environment Notes | 环境说明

| 运行目标 | 条件与入口 | 能得到的证据 |
|:---|:---|:---|
| CPU推导与配置 | [基础CPU环境](../docs/guide.md#base-cpu)；03／04／08／12／14–17及05／11的CPU部分 | 索引、资源、字节、时间或字段关系，不执行目标设备路径 |
| 原生CUDA C++ | [算子优化Quickstart](../topic_discussion/operator_optimization/quickstart.md#triton-environment)；01／02／05／06／07／09还需本机Toolkit、`nvcc`与兼容主机编译器 | 真实编译、数值或资源查询；性能按独立测量入口判断 |
| 单GPU运行时 | [性能机制GPU环境](../topic_discussion/performance_optimization/gpu_quickstart.md#perf-cuda-mechanism-quickstart)或兼容的既有CUDA PyTorch环境；10／11／12／17的GPU部分 | Stream依赖、Graph重放、分配器生命周期或驻留／CPU往返对照；不要求本机CUDA C++编译 |
| 本地集合通信 | [通信CPU环境](../topic_discussion/communication_parallelism/quickstart.md#par-cpu-quickstart)；13使用2／3进程Gloo | 每个rank的集合结果，不证明Ring算法或NCCL带宽 |
| 多GPU性能 | 按[通信与并行Quickstart](../topic_discussion/communication_parallelism/quickstart.md)准备至少两张GPU及目标后端 | 需另行记录拓扑、通信与完成时间，CPU模型不能替代 |
| 阅读与CPU选型练习 | [4.5](./4_5.md)无需GPU；19只用Python标准库 | 构造条件下的筛选、成本与情景判断；真实采用需匹配负载与计费范围的证据 |
