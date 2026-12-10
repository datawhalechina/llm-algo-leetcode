import type { TopicTask } from './topic-task-data'

export const backpropagationTasks: readonly TopicTask[] = [
  {
    number: 0,
    title: "一次训练更新",
    goal: "沿前向、损失、反向和更新追踪参数与梯度，理解它们怎样组成一个训练步。",
    reading: [
      {
        title: "训练闭环与计算图",
        href: "/topic_discussion/backpropagation_training_mechanism/01_training_loop_and_computation_graph.html",
        description: "正文用一次更新说明输入、损失、梯度与优化器的关系。",
      },
    ],
    practice: [
      {
        title: "最小训练接口",
        href: "/00_Prerequisites/12_PyTorch_Minimal_Training_Interface.html",
        description: "Notebook 用小模型把训练和验证循环分开，便于追踪参数的变化。",
      },
    ],
    completion: "能够解释一次训练中梯度何时生成、参数何时变化。",
  },
  {
    number: 1,
    title: "计算图与梯度边界",
    goal: "理解梯度怎样沿计算图回传，以及共享参数、梯度累积和断图会怎样改变结果。",
    reading: [
      {
        title: "自动求导与向量–雅可比积",
        href: "/topic_discussion/backpropagation_training_mechanism/02_autograd_and_transformer_backward.html#核心机制",
        description: "这一节说明局部梯度怎样接收上游信号，以及多条路径为何需要把贡献相加。",
      },
    ],
    practice: [
      {
        title: "PyTorch 自动求导",
        href: "/00_Prerequisites/07_PyTorch_Autograd_and_Backward.html",
        description: "Notebook 展示计算图的建立、反向传播与梯度累积。",
      },
      {
        title: "梯度管理与 no_grad",
        href: "/00_Prerequisites/08_PyTorch_Grad_Hygiene_and_No_Grad.html",
        description: "Notebook 比较清零、禁用梯度记录和切断计算图的效果。",
      },
    ],
    completion: "能够在分支例子中区分未连接的参数、零梯度和已经累积的梯度。",
  },
  {
    number: 2,
    title: "Transformer 局部反向",
    goal: "辨认激活、损失、残差和 Attention 的局部梯度各自依赖哪些前向状态。",
    reading: [
      {
        title: "Transformer 的局部反向",
        href: "/topic_discussion/backpropagation_training_mechanism/02_autograd_and_transformer_backward.html#transformer-中的局部反向",
        description: "这一节把链式法则落到激活、损失和残差等具体运算，并引出 Attention 的反向路径。",
      },
    ],
    practice: [
      {
        title: "激活与损失反向",
        href: "/02_PyTorch_Algorithms/09_Activation_and_Loss_Backward.html",
        description: "Notebook 将手写导数与自动求导的结果作比较。",
      },
      {
        title: "Attention 反向与自定义自动求导",
        href: "/02_PyTorch_Algorithms/10_Attention_Backward_and_Custom_Autograd.html",
        description: "Notebook 展开反向过程中的中间量，并验证自定义梯度。",
      },
    ],
    completion: "能够沿着一个 Attention 例子解释保存状态、局部梯度和输出梯度之间的关系。",
  },
  {
    number: 3,
    title: "损失归约与有效更新",
    goal: "理解微批次、损失归约和混合精度如何共同决定一次有效更新。",
    reading: [
      {
        title: "损失归约、梯度累积与有效更新",
        href: "/topic_discussion/backpropagation_training_mechanism/03_loss_reduction_gradient_accumulation_effective_update.html",
        description: "正文把梯度归一化与优化器步数放进同一条更新链。",
      },
    ],
    practice: [
      {
        title: "梯度累积",
        href: "/02_PyTorch_Algorithms/11_Gradient_Accumulation.html",
        description: "Notebook 比较整批计算与多个微批次累积得到的梯度。",
      },
      {
        title: "混合精度反向传播",
        href: "/02_PyTorch_Algorithms/TRAIN-MIXED-PRECISION-BACKWARD_Mixed_Precision_Backward.html",
        description: "Notebook 展示缩放、反缩放与溢出怎样影响更新。",
      },
    ],
    completion: "能够解释哪种梯度累积设置和给定整批更新等价，以及归一化分母改变后会出现什么差异。",
  },
  {
    number: 4,
    title: "训练状态与显存峰值",
    goal: "追踪参数、梯度、优化器状态、激活和工作区在训练步中的存续时间。",
    reading: [
      {
        title: "训练状态生命周期",
        href: "/topic_discussion/backpropagation_training_mechanism/04_training_state_lifecycle.html",
        description: "正文分解训练步各阶段的状态变化与显存构成。",
      },
    ],
    practice: [
      {
        title: "显存分析与优化",
        href: "/00_Prerequisites/18_Memory_Profiling_and_Optimization.html",
        description: "Notebook 读取训练中的显存指标，展示如何区分张量占用和分配器统计。",
      },
      {
        title: "训练显存账本",
        href: "/02_PyTorch_Algorithms/43_Unified_Training_Memory_Ledger.html",
        description: "Notebook 用同一口径比较参数、梯度、激活和优化器状态。",
      },
    ],
    completion: "能把一次显存峰值放回训练时间线，并说清峰值由哪些同时存活的状态构成。",
  },
  {
    number: 5,
    title: "激活重算与卸载",
    goal: "比较检查点和卸载怎样改变激活的驻留，以及额外开销分别落到计算还是传输。",
    reading: [
      {
        title: "激活检查点与卸载",
        href: "/topic_discussion/backpropagation_training_mechanism/05_checkpointing_and_offload.html",
        description: "正文解释保存、重算、搬运和释放之间的取舍。",
      },
    ],
    practice: [
      {
        title: "激活检查点",
        href: "/02_PyTorch_Algorithms/19_Activation_Checkpointing.html",
        description: "Notebook 比较不同保存方式下的显存与重算开销。",
      },
      {
        title: "激活卸载",
        href: "/02_PyTorch_Algorithms/42_Activation_Offload.html",
        description: "Notebook 展示前后向之间的激活搬运和恢复。",
      },
    ],
    optional: [
      {
        title: "重算与卸载项目",
        href: "/02_PyTorch_Algorithms/76_Activation_Checkpoint_Offload_Benchmark.html",
        description: "项目比较单独使用和组合使用两种策略时的质量、显存与时间。",
      },
    ],
    completion: "能解释一种策略为何能降低峰值，以及它可能在哪个阶段增加耗时。",
  },
  {
    number: 6,
    title: "正确性与性能验证",
    goal: "把梯度、更新和数值稳定性检查与训练时间、峰值显存的比较连起来。",
    reading: [
      {
        title: "正确性、数值稳定与性能证据",
        href: "/topic_discussion/backpropagation_training_mechanism/06_correctness_and_performance_evidence.html",
        description: "正文说明何时比较梯度与更新，何时再解释时间和显存结果。",
      },
    ],
    practice: [
      {
        title: "调试与异常定位",
        href: "/00_Prerequisites/19_Debugging_and_Anomaly_Localization.html",
        description: "Notebook 演示定位异常的梯度和中间张量。",
      },
      {
        title: "性能证据与实验设计",
        href: "/00_Prerequisites/20_Performance_Evidence_and_Experiment_Design.html",
        description: "Notebook 给出固定工作负载、记录误差及比较结果的实验框架。",
      },
    ],
    optional: [
      {
        title: "训练性能基线",
        href: "/02_PyTorch_Algorithms/73_Training_Performance_Analysis.html",
        description: "项目在固定输入下同时记录质量、吞吐、单步时间和峰值。",
      },
      {
        title: "基于剖析的端到端优化",
        href: "/02_PyTorch_Algorithms/74_Profiling_Driven_End_to_End_Optimization.html",
        description: "项目展示如何从瓶颈归因得出候选和复测条件。",
      },
    ],
    completion: "能用同一批数据比较改动前后的梯度误差、单步耗时和峰值显存，并说明误差是否在可接受范围内。",
  },
]
