import type { TopicTask } from './topic-task-data'

export const performanceTasks: readonly TopicTask[] = [
  {
    number: 0,
    title: "明确问题并建立基线",
    goal: "同样是训练慢或延迟高，只有在明确输入、负载和测量范围时，前后的数字才可以比较。",
    reading: [
      {
        title: "明确优化目标与比较条件",
        href: "/topic_discussion/performance_optimization/01_performance_problem_and_benchmark.html",
        description: "正文用训练步与服务请求解释什么是基线、测量边界和质量门槛。",
      },
    ],
    choices: [
      {
        title: "训练基线 · 分段时间与峰值显存",
        href: "/02_PyTorch_Algorithms/73_Training_Performance_Analysis.html",
        description: "覆盖固定训练步中取批、前向、反向和更新的时间记录。",
      },
      {
        title: "推理基线 · 单卡请求测量",
        href: "/02_PyTorch_Algorithms/66_Inference_Performance_Comparison.html",
        description: "用固定请求集区分首内容延迟、生成时间与请求结束。",
      },
    ],
    completion: "基线记录包含固定负载、目标指标、质量约束和可复算的原始样本。",
  },
  {
    number: 1,
    title: "定位耗时、等待与显存峰值",
    goal: "时间线说明依赖和等待怎样延长任务，显存时间线说明峰值时对象为什么同时驻留。",
    reading: [
      {
        title: "时间线与关键路径",
        href: "/topic_discussion/performance_optimization/methods/03_time_breakdown_and_trace_reading.html",
        description: "用事件顺序找出实际延长完成时间的等待。",
      },
      {
        title: "显存时间线与驻留",
        href: "/topic_discussion/performance_optimization/methods/04_memory_timeline_and_residency.html",
        description: "比较对象的创建和释放时间，定位真正形成峰值的重叠。",
      },
    ],
    practice: [
      {
        title: "Part 02 · 关键路径",
        href: "/02_PyTorch_Algorithms/PERF-TRACE_Trace_Dependencies_and_Critical_Path.html",
        description: "练习把事件依赖和可重叠的时间分开，解释关键路径怎样变化。",
      },
    ],
    completion: "时间和显存的观察记录能指明发生问题的阶段、对象和依赖。",
  },
  {
    number: 2,
    title: "判断限制与选择改动",
    goal: "热点只指出花时间的位置。决定怎样改，还需要知道计算、带宽、通信和 I/O 中哪个因素限制了结果。",
    reading: [
      {
        title: "资源约束与候选代价",
        href: "/topic_discussion/performance_optimization/02_observability_and_profiling.html",
        description: "正文从测量信号推断主要限制，并把推断变成可复测的比较。",
      },
      {
        title: "计算、通信与 I/O",
        href: "/topic_discussion/performance_optimization/05_compute_communication_and_io.html",
        description: "对比不同资源的等待来源，解释通信或搬运何时暴露在关键路径上。",
      },
    ],
    practice: [
      {
        title: "Part 02 · 约束到候选",
        href: "/02_PyTorch_Algorithms/PERF-CANDIDATE_Constraint_to_Candidate_and_Cost_Transfer.html",
        description: "练习用已有证据筛选候选，写清改动影响的工作及新增代价。",
      },
    ],
    completion: "一个候选有现象、受限对象、可验证的解释，以及预计节省和增加的开销。",
  },
  {
    number: 3,
    title: "改善训练步骤与状态开销",
    goal: "训练步由数据准备、前向、反向和更新组成。节省一个阶段的显存，可能增加另一个阶段的计算或搬运。",
    reading: [
      {
        title: "训练输入、状态与资源",
        href: "/topic_discussion/performance_optimization/03_training_memory_ledger.html",
        description: "正文用训练状态账本连接显存峰值、计算重算和数据等待。",
      },
    ],
    practice: [
      {
        title: "Part 02 · 检查点与卸载对照",
        href: "/02_PyTorch_Algorithms/76_Activation_Checkpoint_Offload_Benchmark.html",
        description: "在可比训练条件下追踪显存、时间和梯度一致性，比较重算与搬运的折中。",
      },
    ],
    completion: "训练对照记录包含有效工作量、每步时间、峰值状态和训练质量。",
  },
  {
    number: 4,
    title: "改善推理延迟、吞吐与容量",
    goal: "请求的首内容等待、持续生成和并发容量受不同资源影响，改善其中一项未必改善另外两项。",
    reading: [
      {
        title: "推理延迟、吞吐与状态容量",
        href: "/topic_discussion/performance_optimization/04_inference_memory_and_kv_cache.html",
        description: "正文用请求工作量和 KV 状态解释固定负载收益与扩容收益。",
      },
    ],
    practice: [
      {
        title: "Part 02 · KV Cache 生命周期与容量控制",
        href: "/02_PyTorch_Algorithms/37_KV_Cache_Lifecycle_and_Capacity_Control.html",
        description: "练习用块数和引用关系解释请求驻留以及容量不足的代价。",
      },
    ],
    completion: "推理对照说明请求分布、质量口径、延迟、吞吐和可接纳容量。",
  },
  {
    number: 5,
    title: "验证单项改动的收益",
    goal: "候选配置可能回退到旧执行路径。即使路径正确，一次更快的测量也不足以分辨收益和波动。",
    reading: [
      {
        title: "单项执行与验证",
        href: "/topic_discussion/performance_optimization/06_cost_model_and_production_decision.html",
        description: "正文把实际执行、原始记录、配对比较和采用条件接起来。",
      },
    ],
    practice: [
      {
        title: "Part 02 · 配对基准与回归阈值",
        href: "/02_PyTorch_Algorithms/PERF-REGRESSION_Paired_Benchmark_and_Regression_Thresholds.html",
        description: "练习对同一负载比较多轮结果，判断性能变化是否超出波动与回归门槛。",
      },
    ],
    completion: "单项比较包含实际执行证据、配对结果、变动范围和质量检查。",
  },
  {
    number: 6,
    title: "组合策略与瓶颈转移",
    goal: "几项改动一起运行时可能互相抵消，也可能把等待转移到别的阶段。",
    reading: [
      {
        title: "策略组合与瓶颈转移",
        href: "/topic_discussion/performance_optimization/07_end_to_end_performance_engineering.html",
        description: "正文解释为什么需要比较最佳单项与组合，并复查出现的新瓶颈。",
      },
    ],
    practice: [
      {
        title: "Part 02 · 策略相互作用",
        href: "/02_PyTorch_Algorithms/PERF-COMPOSITION_Strategy_Interaction_and_Bottleneck_Shift.html",
        description: "练习用同口径结果分析组合是否有额外收益。",
      },
    ],
    optional: [
      {
        title: "Part 05 · 性能优化与回归项目",
        href: "/05_Integrated_Projects_and_Decisions/03_Performance_Optimization_Delivery/index.html",
        description: "项目提供完整负载对照和回归验证的交付场景。",
      },
    ],
    completion: "组合方案与最佳可用单项的对照包含新增收益、代价、失败样本和回退理由。",
  },
]
