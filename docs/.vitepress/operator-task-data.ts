import type { TopicTask } from './topic-task-data'

export const operatorTasks: readonly TopicTask[] = [
  {
    number: 0,
    title: '从向量加法建立比较基线',
    goal: '同一组输入用于比较 PyTorch 和 Triton 的向量加法。这个例子把输出核对与耗时比较放在同一份基线里。',
    reading: [{
      title: '优化对象与比较基线',
      href: '/topic_discussion/operator_optimization/01_optimization_targets_and_baselines.html',
      description: '正文解释两种实现怎样核对输出，以及设备侧计时和完整调用各包含哪些开销。',
    }],
    practice: [{
      title: 'Part 03 · Triton 向量加法',
      href: '/03_Triton_Kernels/01_Triton_Vector_Addition.html',
      description: '练习用 1023、1024、1025 等长度对比 PyTorch 输出，展示整块和尾块的处理。GPU 计时部分比较同一窗口内的耗时。',
    }],
    optional: [{
      title: '实验环境与预检',
      href: '/topic_discussion/operator_optimization/quickstart.html',
      description: '介绍运行 Triton 或 CUDA 练习所需的环境和预检项目。',
    }],
    completion: '练习结果包括参考输出与尾块对照。有计时记录时，还能看出比较覆盖的时间范围和对应的加速比。',
  },
  {
    number: 1,
    title: "图编译、融合与准备成本",
    goal: "图编译可以合并计算并减少中间读写。第一次捕获与编译要花时间，输入变化还可能触发新版本。",
    reading: [
      {
        title: "图编译与融合",
        href: "/topic_discussion/operator_optimization/02_graph_compilation_and_fusion.html",
        description: "正文对照图捕获、融合和执行路径，说明哪些开销由准备阶段承担。",
      },
    ],
    practice: [
      {
        title: "Part 03 · 图捕获与版本复用",
        href: "/03_Triton_Kernels/21_Torch_Compile_Graph_Reuse.html",
        description: "练习观察输入变化时的捕获和重编译，以及在哪些形状下能复用版本。",
      },
    ],
    completion: "记录包含相同输入的结果、首次准备与重复运行的耗时，以及复用条件。",
  },
  {
    number: 2,
    title: "布局、逐元素融合与归约",
    goal: "张量布局决定相邻线程读取哪些地址。融合和归约决定中间结果何时读写和合并。",
    reading: [
      {
        title: "内核语义与访存",
        href: "/topic_discussion/operator_optimization/03_kernel_semantics_and_memory.html",
        description: "正文比较布局、逐元素融合和归约的访问方式以及边界条件。",
      },
    ],
    practice: [
      {
        title: "Part 03 · 二维布局与访存",
        href: "/03_Triton_Kernels/02_Triton_Layouts_and_Memory_Access.html",
        description: "练习让相同逻辑元素按不同物理布局读取，核对索引和尾块。",
      },
      {
        title: "Part 03 · 融合 RMSNorm",
        href: "/03_Triton_Kernels/04_Triton_Fused_RMSNorm.html",
        description: "练习用一行归约观察读写变化及其数值核对。",
      },
    ],
    completion: "布局与实现对照能解释输出边界、访存方式和中间数据的变化。",
  },
  {
    number: 3,
    title: "矩阵分块与注意力计算",
    goal: "矩阵计算可以重复利用输入块，注意力也能逐块处理历史数据，减少完整分数矩阵写回。",
    reading: [
      {
        title: "矩阵与注意力的数据路径",
        href: "/topic_discussion/operator_optimization/04_attention_and_inference_data_paths.html",
        description: "正文对照 GEMM 分块、尾部融合和注意力在线状态。",
      },
    ],
    practice: [
      {
        title: "Part 03 · Triton GEMM",
        href: "/03_Triton_Kernels/05_Triton_GEMM_Tutorial.html",
        description: "练习观察输出块和 K 维分块怎样复用输入。",
      },
      {
        title: "Part 03 · FlashAttention",
        href: "/03_Triton_Kernels/11_Triton_Flash_Attention.html",
        description: "练习维护在线 Softmax 的数值状态，对照分块与参考输出。",
      },
    ],
    completion: "分块实现记录能对应上被复用的输入、减少的中间读写和数值边界。",
  },
  {
    number: 4,
    title: "编译产物、资源与配置调优",
    goal: "同一段代码换一种块大小或流水配置，寄存器、驻留和实际执行都会变。",
    reading: [
      {
        title: "测量与自动调优",
        href: "/topic_discussion/operator_optimization/05_measurement_profiling_and_autotuning.html",
        description: "正文把实际调用、编译产物和指标联系起来，解释怎样比较候选配置。",
      },
    ],
    practice: [
      {
        title: "Part 03 · 自动调优与 Profiling",
        href: "/03_Triton_Kernels/09_Triton_Autotune_and_Profiling.html",
        description: "练习在配对条件下对比配置，观察准备成本和稳态时间。",
      },
      {
        title: "Part 03 · 编译产物与执行",
        href: "/03_Triton_Kernels/18_Triton_Compilation_Artifacts_and_Execution.html",
        description: "练习把生成代码、资源信息和运行记录对应起来。",
      },
    ],
    completion: "能核对每种配置实际生成的内核，用相同输入比较耗时和资源使用，并确认输出是否正确。",
  },
  {
    number: 5,
    title: "传输、提交与显存生命周期",
    goal: "内核之外的传输、提交和缓冲驻留也占时间或显存。能否重叠取决于数据依赖和缓冲所有权。",
    reading: [
      {
        title: "CUDA 执行与运行时约束",
        href: "/topic_discussion/operator_optimization/06_cuda_execution_and_runtime_constraints.html",
        description: "正文比较传输与计算重叠、图重放和缓冲复用的适用条件。",
      },
    ],
    practice: [
      {
        title: "Part 04 · Stream 与传输",
        href: "/04_CUDA_and_System_Optimization/10_PyTorch_CUDA_Streams_and_Transfer.html",
        description: "练习比较同步和异步传输，观察依赖允许时怎样隐藏等待。",
      },
      {
        title: "Part 04 · CUDA Graph 与 JIT 编译",
        href: "/04_CUDA_and_System_Optimization/11_CUDA_Graph_and_JIT_Compile.html",
        description: "练习区分捕获成本、重放和输入更新的条件。",
      },
    ],
    completion: "一份执行记录能指出暴露等待来源，说明重放、重叠或复用改善了哪段时间。",
  },
  {
    number: 6,
    title: "接口、组件与负载复测",
    goal: "内核局部变快后，复制、转置、同步或框架接口的开销仍会影响完整调用。",
    reading: [
      {
        title: "用同一批输入比较算子替换前后",
        href: "/topic_discussion/operator_optimization/07_integration_benchmarking_and_adoption.html",
        description: "正文从数值和接口约束走到组件比较，说明局部收益如何验证。",
      },
    ],
    practice: [
      {
        title: "Part 03 · 算子接入 PyTorch",
        href: "/03_Triton_Kernels/19_Triton_PyTorch_Op_Integration.html",
        description: "练习核对算子输入、输出与集成接口。",
      },
      {
        title: "Part 03 · 同权重解码器块对照",
        href: "/03_Triton_Kernels/20_Triton_Llama3_Block_Project.html",
        description: "项目在相同权重下检查完整 Block 的结果和时间。",
      },
    ],
    optional: [
      {
        title: "Part 05 · 算子优化交付",
        href: "/05_Integrated_Projects_and_Decisions/05_Operator_Optimization_Delivery/index.html",
        description: "项目提供更完整的组件集成和负载复测场景。",
      },
    ],
    completion: "组件对照包含相同权重和输入、输出误差、真实执行路径及端到端耗时。",
  },
]
