import type { TopicTask } from './topic-task-data'

export const communicationTasks: readonly TopicTask[] = [
  {
    number: 0,
    title: "切分对象与设备拓扑",
    goal: "从单设备的容量或耗时限制出发，理解为什么要复制或切分，以及设备连接为什么会影响选择。",
    reading: [
      {
        title: "并行的起点与通信约束",
        href: "/topic_discussion/communication_parallelism/01_why_parallel_and_communication.html",
        description: "正文把容量、时间与设备连接带宽对应到并行方案。",
      },
    ],
    practice: [
      {
        title: "通信拓扑",
        href: "/01_Hardware_Math_and_Systems/05_Communication_Topologies.html",
        description: "Notebook 比较不同拓扑下传输路径和有效带宽的差别。",
      },
    ],
    completion: "能描述一个训练负载要切分的对象以及跨设备传输的内容。",
  },
  {
    number: 1,
    title: "数据并行与一致更新",
    goal: "理解各设备的局部梯度怎样通过集合通信形成一致更新。",
    reading: [
      {
        title: "数据并行与同步",
        href: "/topic_discussion/communication_parallelism/02_data_parallel_and_synchronization.html",
        description: "正文说明复制模型、切分批次和梯度归约的关系。",
      },
    ],
    practice: [
      {
        title: "NCCL 与 All-Reduce",
        href: "/01_Hardware_Math_and_Systems/20_NCCL_and_AllReduce_Basics.html",
        description: "Notebook 用通信示例解释集合操作怎样汇总并分发结果。",
      },
    ],
    completion: "能画出一次数据并行更新的同步点，并解释各卡的梯度最后是求和还是取平均。",
  },
  {
    number: 2,
    title: "训练状态分片",
    goal: "比较复制和分片保存参数、梯度及优化器状态的容量收益和通信代价。",
    reading: [
      {
        title: "状态分片与 ZeRO / FSDP",
        href: "/topic_discussion/communication_parallelism/03_state_sharding_and_zero.html",
        description: "正文比较常见分片边界和状态重建时机。",
      },
    ],
    practice: [
      {
        title: "显存计算与 ZeRO",
        href: "/01_Hardware_Math_and_Systems/06_VRAM_Calculation_and_ZeRO.html",
        description: "Notebook 用显存账本估算不同分片策略。",
      },
      {
        title: "ZeRO 分片模拟",
        href: "/02_PyTorch_Algorithms/27_ZeRO_Optimizer_Sim.html",
        description: "Notebook 展示训练状态分片之后各设备承担的存储和通信。",
      },
    ],
    optional: [
      {
        title: "训练状态并行项目",
        href: "/02_PyTorch_Algorithms/79_Distributed_Parallel_Benchmark.html",
        description: "项目用多卡工作负载比较训练规模与单步性能。",
      },
    ],
    completion: "能指出 ZeRO 不同阶段节省的状态，以及新增的收集、同步或重建操作。",
  },
  {
    number: 3,
    title: "模型内部切分与设备网格",
    goal: "比较层、张量和上下文的切分方式，以及它们如何组合到设备网格。",
    reading: [
      {
        title: "流水线、张量与上下文并行",
        href: "/topic_discussion/communication_parallelism/04_pipeline_and_tensor_parallel.html",
        description: "正文把不同切分方式的同步点和适用约束放在一起。",
      },
    ],
    practice: [
      {
        title: "流水线微批次",
        href: "/02_PyTorch_Algorithms/28_Pipeline_Parallelism_MicroBatch.html",
        description: "Notebook 展示不同微批次的调度与流水线空泡。",
      },
      {
        title: "张量并行模拟",
        href: "/02_PyTorch_Algorithms/29_Tensor_Parallelism_Sim.html",
        description: "Notebook 展开层内矩阵运算的分片和归约。",
      },
      {
        title: "上下文与序列并行",
        href: "/02_PyTorch_Algorithms/PAR-CONTEXT_Context_and_Sequence_Parallelism.html",
        description: "Notebook 展示序列维度的切分怎样改变计算与通信。",
      },
    ],
    optional: [
      {
        title: "模型内部并行项目",
        href: "/02_PyTorch_Algorithms/87_Model_Internal_Parallel_Benchmark.html",
        description: "项目比较 TP、PP 和 CP 的组合布局及扩展效果。",
      },
    ],
    completion: "能描述一种网格配置中每个并行维度负责的计算和通信。",
  },
  {
    number: 4,
    title: "专家并行与副本路由",
    goal: "区分专家并行中的 token 派送和服务副本间的请求路由，观察少数专家或副本过载时，哪些步骤或请求会等得更久。",
    reading: [
      {
        title: "专家并行与通信热点",
        href: "/topic_discussion/communication_parallelism/05_expert_parallel_and_communication_hotspots.html",
        description: "正文解释路由、负载分布和通信热点的联系。",
      },
    ],
    practice: [
      {
        title: "MoE 专家并行",
        href: "/02_PyTorch_Algorithms/46_MoE_Expert_Parallel.html",
        description: "Notebook 展示 token 在专家间的分布与交换。",
      },
      {
        title: "服务副本路由",
        href: "/02_PyTorch_Algorithms/PAR-REPLICA_Serving_Replica_Routing.html",
        description: "Notebook 比较缓存命中、排队和负载均衡之间的取舍。",
      },
    ],
    optional: [
      {
        title: "专家并行项目",
        href: "/02_PyTorch_Algorithms/80_MoE_Expert_Parallel_Benchmark.html",
        description: "项目记录 token 分布、All-to-All 和最慢设备的耗时。",
      },
    ],
    completion: "能从路由结果解释不均衡的来源，并说明它怎样引入通信等待或排队延迟。",
  },
  {
    number: 5,
    title: "通信剖析与计算重叠",
    goal: "在时间线上分辨真正阻塞进度的通信和已被计算覆盖的通信。",
    reading: [
      {
        title: "通信剖析与重叠",
        href: "/topic_discussion/communication_parallelism/06_communication_profiling_and_overlap.html",
        description: "正文把通信调用、同步依赖和训练关键路径对应起来。",
      },
    ],
    practice: [
      {
        title: "通信调度优化",
        href: "/01_Hardware_Math_and_Systems/27_Communication_Scheduling_Optimization.html",
        description: "Notebook 演示调度与计算重叠的基本机制。",
      },
      {
        title: "NCCL 通信剖析",
        href: "/02_PyTorch_Algorithms/47_Communication_Profiling_with_NCCL.html",
        description: "Notebook 展示如何从记录中定位通信等待。",
      },
    ],
    completion: "能指出一个等待段属于哪个通信操作，以及重叠后端到端时间是否变化。",
  },
  {
    number: 6,
    title: "比较多种并行组合",
    goal: "把容量、拓扑、恢复条件和测量结果放在一起比较组合并行。",
    reading: [
      {
        title: "并行基准与决策",
        href: "/topic_discussion/communication_parallelism/07_benchmark_and_parallel_decision.html",
        description: "正文说明怎样在相同模型、批次大小和设备条件下比较耗时、显存和恢复时间。",
      },
    ],
    practice: [
      {
        title: "并行策略决策框架",
        href: "/01_Hardware_Math_and_Systems/26_Parallel_Strategy_Decision_Framework.html",
        description: "Notebook 把容量、拓扑和通信成本变成可比较的条件。",
      },
      {
        title: "并行策略选择",
        href: "/02_PyTorch_Algorithms/49_Parallelism_Strategy_Selection.html",
        description: "Notebook 结合场景约束比较多个策略。",
      },
    ],
    completion: "能说明这套并行方案在哪种设备和训练规模下值得用，以及换了卡数、连接方式或负载后哪些结果需要重测。",
  },
]
