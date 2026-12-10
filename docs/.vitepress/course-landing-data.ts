// Curated entry points for Part and group landing pages.
// A lesson pair contains its display label and its Markdown filename without the extension.
export const partRoute = (number: string) => `part-${number}`
export const groupRoute = (id: string) => `group-${id.toLowerCase().replace('_', '-')}`

interface Group {
  id: string
  title: string
  description: string
  startNote: string
  lessons: [title: string, file: string][]
  map?: string
}

interface Part {
  number: string
  folder: string
  title: string
  description: string
  startNote: string
  firstGroup: string
  map?: string
  groups: Group[]
}

export const parts: Part[] = [
  {
    number: "00",
    folder: "00_Prerequisites",
    title: "Python、PyTorch 与实验基础",
    description: "按需补齐 Python、张量、自动求导、训练循环和诊断，后续 Notebook 可以直接复用这些基本操作。",
    startNote: "已有 Python 基础可以从 0B 的 PyTorch 张量与自动求导开始。",
    firstGroup: "0A",
    map: "part00_learning_route.svg",
    groups: [
      {
        id: "0A", title: "0A 基础语言与数据表示",
        description: "用 Python、数组和配置把输入整理成可复查的数据。",
        startNote: "检查数据类型、容器和函数接口。",
        lessons: [
          ["01. Python 基础与数据表示", "01_Python_Essentials_for_LLM"],
          ["02. NumPy 与 Einsum", "02_NumPy_and_Einsum"],
          ["03. Python 面向对象与工具模式", "03_Python_OOP_and_Utility_Patterns"],
          ["04. Python 配置与数据入口", "04_Python_Config_and_Data_Entry"],
        ],
        map: "0a_language_data_map.svg",
      },
      {
        id: "0B", title: "0B PyTorch 张量与自动求导",
        description: "理解张量的形状、布局、索引和梯度。",
        startNote: "先观察张量形状和基础运算的输入输出。",
        lessons: [
          ["05. PyTorch 张量基础操作", "05_PyTorch_Tensor_Fundamentals"],
          ["06. PyTorch 张量布局与索引", "06_PyTorch_Tensor_Layout_and_Indexing"],
          ["07. PyTorch 自动求导与反向传播", "07_PyTorch_Autograd_and_Backward"],
          ["08. PyTorch 梯度习惯与无梯度模式", "08_PyTorch_Grad_Hygiene_and_No_Grad"],
        ],
        map: "0b_tensor_autograd_map.svg",
      },
      {
        id: "0C", title: "0C PyTorch 模型构建",
        description: "把模块、参数、损失和优化器接成训练循环。",
        startNote: "先看参数与子模块如何注册。",
        lessons: [
          ["09. PyTorch nn.Module 基础", "09_PyTorch_nn_Module_Basics"],
          ["10. PyTorch 状态管理与持久化", "10_PyTorch_State_dict_and_Persistence"],
          ["11. PyTorch 优化器与损失函数", "11_PyTorch_Optimizers_and_Loss"],
          ["12. PyTorch 最小训练接口", "12_PyTorch_Minimal_Training_Interface"],
        ],
        map: "0c_model_training_map.svg",
      },
      {
        id: "0D", title: "0D Transformer Block 数据流与组件基础",
        description: "沿 Transformer Block 的残差通路理解各组件分工。",
        startNote: "沿一次前向跟踪张量及残差支路。",
        lessons: [
          ["13. Transformer Block 数据流与残差通路", "13_Transformer_Block_Dataflow_and_Residual_Stream"],
          ["14. 激活函数", "14_Activation_Functions"],
          ["15. 归一化技术", "15_Normalization_Techniques"],
          ["16. Attention 机制导论", "16_Attention_Mechanism_Intro"],
        ],
        map: "0d_training_model_map.svg",
      },
      {
        id: "0E", title: "0E 运行诊断与实验基础",
        description: "给调试与性能比较建立可重现的证据。",
        startNote: "先跟踪一次运行的时间与关键活动。",
        lessons: [
          ["17. PyTorch 性能分析基础", "17_PyTorch_Profiling_Basics"],
          ["18. 显存分析与优化", "18_Memory_Profiling_and_Optimization"],
          ["19. 调试与异常定位", "19_Debugging_and_Anomaly_Localization"],
          ["20. 性能证据与实验设计", "20_Performance_Evidence_and_Experiment_Design"],
        ],
        map: "0e_debugging_performance_map.svg",
      },
    ],
  },
  {
    number: "01",
    folder: "01_Hardware_Math_and_Systems",
    title: "硬件、数学与系统",
    description: "把精度、显存、访存、通信和执行模型变成可计算、可复查的系统约束。",
    startNote: "关心 GPU 与显存时先读 1B，从单卡的计算与访存建立直觉。",
    firstGroup: "1B",
    map: "part01_learning_route.svg",
    groups: [
      {
        id: "1A", title: "1A 数值与规模",
        description: "把数据精度、参数量和计算量换成容量与算力预算。",
        startNote: "先核算不同数值格式的表示范围与字节数。",
        lessons: [
          ["01. 大模型的数据格式与混合精度", "01_Data_Types_and_Precision"],
          ["02. 大模型参数量与 FLOPs", "02_LLM_Params_and_FLOPs"],
          ["21. 量化理论与 INT4/INT8", "21_Quantization_Theory_and_INT4_INT8"],
          ["22. MoE 参数量与计算量关系", "22_MoE_Parameter_and_Compute"],
        ],
        map: "1a_numerical_foundations_map.svg",
      },
      {
        id: "1B", title: "1B 单设备执行、内存与访存",
        description: "判断单卡计算、片上存储和显存访问如何相互限制。",
        startNote: "先画出 GPU 内存层级和一次数据读写的路径。",
        lessons: [
          ["03. GPU 物理架构、内存层级与核心硬件单元", "03_GPU_Architecture_and_Memory"],
          ["11. KV Cache 与显存增长", "11_KV_Cache_and_Memory_Growth"],
          ["13. 性能分析与瓶颈定位", "13_Profiling_and_Bottleneck_Analysis"],
          ["14. FlashAttention 显存模型", "14_FlashAttention_Memory_Model"],
        ],
        map: "1b_single_gpu_memory_map.svg",
      },
      {
        id: "1C", title: "1C 通信、并行与容错",
        description: "理解多卡通信、训练状态切分和恢复代价。",
        startNote: "先看设备连接怎样改变数据交换路径。",
        lessons: [
          ["05. 通信拓扑", "05_Communication_Topologies"],
          ["20. NCCL 与 AllReduce 基础", "20_NCCL_and_AllReduce_Basics"],
          ["06. 显存计算与 ZeRO", "06_VRAM_Calculation_and_ZeRO"],
          ["28. 容错与 Checkpointing", "28_Fault_Tolerance_and_Checkpointing"],
        ],
        map: "1c_distributed_memory_map.svg",
      },
      {
        id: "1D", title: "1D 执行模型、异步调度与算子映射",
        description: "理解工作如何映射到 CPU、GPU 及异步任务。",
        startNote: "先看主机提交、设备执行和同步怎样衔接。",
        lessons: [
          ["07. CPU/GPU 异构调度", "07_CPU_GPU_Heterogeneous_Scheduling"],
          ["08. CUDA/Triton 编程模型", "08_Programming_Models_CUDA_Triton"],
          ["16. Warp / Block / Shared Memory", "16_Warp_Block_SharedMemory_Basics"],
          ["17. CUDA Stream 与异步", "17_CUDA_Stream_and_Asynchrony"],
        ],
        map: "1d_execution_programming_map.svg",
      },
      {
        id: "1E", title: "1E 编译与后端",
        description: "理解图变换、融合、动态形状和后端如何改变执行路径。",
        startNote: "先从一条计算链跟踪图优化怎样改变执行计划。",
        lessons: [
          ["09. AI 编译器与图优化", "09_AI_Compilers_and_Graph_Optimization"],
          ["19. 算子融合导论", "19_Operator_Fusion_Introduction"],
          ["30. 动态 Shape 处理", "30_Dynamic_Shape_Handling"],
          ["32. 编译阶段与目标计划", "32_TVM_MLIR_Deep_Practice"],
        ],
        map: "1e_compiler_hardware_map.svg",
      },
      {
        id: "1F", title: "1F 硬件适配与系统约束",
        description: "在兼容性、隔离和成本约束下判断硬件方案。",
        startNote: "先核对模型和目标设备的软件支持。",
        lessons: [
          ["10. 加速器选型与软件栈适配", "10_Domestic_AI_Chips_Overview"],
          ["31. GPU 虚拟化与 MIG", "31_GPU_Virtualization_and_MIG"],
          ["33. TCO 与成本模型", "33_TCO_and_Cost_Model"],
          ["34. 异构加速器与运行时约束", "34_Heterogeneous_Accelerators_and_Runtime_Constraints"],
        ],
        map: "1f_hardware_adaptation_system_map.svg",
      },
    ],
  },
  {
    number: "02",
    folder: "02_PyTorch_Algorithms",
    title: "PyTorch 算法实战",
    description: "用可运行的 Notebook 搭出模型组件，验证训练与推理机制，再到项目中测量和比较方案。",
    startNote: "第一次进入 Part 02，从归一化和注意力开始。基础练习可用 CPU。",
    firstGroup: "2_1",
    map: "part02_learning_map.svg",
    groups: [
      {
        id: "2_1", title: "2.1 Decoder 组件与注意力",
        description: "把归一化、前馈、位置编码和注意力拆成可独立运行的练习。",
        startNote: "用热身练习核对张量形状和基本运算，再进入组件。",
        lessons: [
          ["00. PyTorch 热身", "00_PyTorch_Warmup"],
          ["01. RMSNorm 教程", "01_RMSNorm_Tutorial"],
          ["02. SwiGLU 激活", "02_SwiGLU_Activation"],
          ["03. 旋转位置编码教程", "03_RoPE_Tutorial"],
          ["04. 多头注意力", "04_Attention_MHA_GQA"],
        ],
      },
      {
        id: "2_2", title: "2.2 模型架构",
        description: "搭起一个 Decoder Block，再比较专家与长序列架构。",
        startNote: "先把注意力、前馈、归一化和残差接成完整块。",
        lessons: [
          ["05. LLaMA3 Block 教程", "05_LLaMA3_Block_Tutorial"],
          ["06. MoE 路由器", "06_MoE_Router"],
          ["44. 局部、滑动窗口与稀疏注意力", "44_Local_Sliding_and_Sparse_Attention"],
          ["45. 线性注意力与递推状态", "45_Linear_Attention_and_Recurrent_State"],
        ],
      },
      {
        id: "2_3", title: "2.3 反向传播与训练控制",
        description: "跟踪反向梯度、有效更新和训练状态。",
        startNote: "先实现激活与损失的局部反向，核对梯度。",
        lessons: [
          ["09. 激活与损失反向传播", "09_Activation_and_Loss_Backward"],
          ["10. Attention 反向传播与自定义 Autograd", "10_Attention_Backward_and_Custom_Autograd"],
          ["11. 梯度累积", "11_Gradient_Accumulation"],
          ["12. 优化器更新与学习率调度", "12_Optimizer_Updates_and_Learning_Rate_Scheduling"],
          ["19. 激活检查点", "19_Activation_Checkpointing"],
        ],
        map: "2_3_training_control_learning_path.svg",
      },
      {
        id: "2_4", title: "2.4 监督微调与参数适配",
        description: "确认何时微调，再确定数据、监督范围与参数更新方式。",
        startNote: "先判断当前失败是否需要通过微调解决。",
        lessons: [
          ["33. 后训练准入与阶段选择", "33_Fine_Tuning_Readiness"],
          ["32. SFT 数据契约与泄漏审计", "32_Data_Engineering_for_SFT"],
          ["13. SFT 监督边界与损失", "13_SFT_Training_Loop"],
          ["14. 低秩适配教程", "14_LoRA_Tutorial"],
          ["15. SFT 有效更新与训练闭环", "15_End_to_End_Fine_Tuning_Experiment"],
        ],
        map: "2_4_sft_learning_path.svg",
      },
      {
        id: "2_5", title: "2.5 偏好优化与对齐",
        description: "根据反馈信号选择偏好优化或强化学习，并检查对齐表现。",
        startNote: "先分辨偏好标签、奖励和评测样本各自的用途。",
        lessons: [
          ["50. 偏好数据与对齐评测", "50_Preference_Data_and_Evaluation"],
          ["17. 直接偏好优化损失", "17_DPO_Loss_Tutorial"],
          ["16. RLHF / PPO 资源与状态", "16_RLHF_PPO_Memory"],
          ["18. 组相对策略优化与可验证奖励", "18_GRPO_Loss_Tutorial"],
        ],
        map: "2_5_alignment_learning_path.svg",
      },
      {
        id: "2_6", title: "2.6 推理执行与生成加速",
        description: "区分单次前向、逐词元选择和历史缓存读取。",
        startNote: "先从采样或贪心选择看到一次解码怎样推进。",
        lessons: [
          ["21. 解码策略", "21_Decoding_Strategies"],
          ["20. FlashAttention 模拟", "20_FlashAttention_Sim"],
          ["MoE 词元分组与专家执行", "INF-MOE-EXECUTION_MoE_Inference_Dispatch_and_Expert_Execution"],
          ["22. vLLM 分页注意力", "22_vLLM_PagedAttention"],
        ],
      },
      {
        id: "2_7", title: "2.7 KV Cache 与 Serving 系统",
        description: "理解缓存的分配、复用及其如何影响服务调度。",
        startNote: "先观察缓存块分配、回收和容量变化。",
        lessons: [
          ["37. KV Cache Lifecycle and Capacity Control", "37_KV_Cache_Lifecycle_and_Capacity_Control"],
          ["24. Prefix Cache 匹配与复用", "24_Prefix_Cache_Matching_and_Reuse"],
          ["36. Decode Scheduling", "36_Decode_Scheduling"],
          ["38. Prefill/Decode 调度", "38_Prefill_Decode_Scheduling"],
        ],
      },
      {
        id: "2_8", title: "2.8 量化与低比特适配",
        description: "按量化对象比较表示、校准、部署与低比特适配。",
        startNote: "用一个 W8A16 练习建立表示和量化粒度的概念。",
        lessons: [
          ["25. W8A16 量化", "25_Quantization_W8A16"],
          ["52. 量化校准与误差控制", "52_Quantization_Calibration_and_Error"],
          ["26. QLoRA 与 4-bit 量化", "26_QLoRA_and_4bit_Quantization"],
          ["41. FP8 运行时低精度路径", "41_FP8_Runtime_Low_Precision_Paths"],
          ["54. KV Cache 量化策略", "54_KV_Cache_Quantization_Strategies"],
        ],
        map: "2_8_quantization_learning_path.svg",
      },
      {
        id: "2_9", title: "2.9 通信与并行",
        description: "比较训练状态、计算、专家或请求的切分方式和通信开销。",
        startNote: "先跟踪切分前后训练状态怎样驻留与同步。",
        lessons: [
          ["27. ZeRO 优化器模拟", "27_ZeRO_Optimizer_Sim"],
          ["28. Pipeline 并行微批次", "28_Pipeline_Parallelism_MicroBatch"],
          ["29. Tensor 并行模拟", "29_Tensor_Parallelism_Sim"],
          ["46. MoE 专家并行", "46_MoE_Expert_Parallel"],
          ["47. NCCL 通信 profiling", "47_Communication_Profiling_with_NCCL"],
        ],
        map: "2_9_parallelism_learning_path.svg",
      },
      {
        id: "2_10", title: "2.10 项目验证与工程收口",
        description: "按实际目标选一个项目，在固定条件下复测质量和资源开销。",
        startNote: "从单卡推理基线练习建立模型、输入和测量协议。",
        lessons: [
          ["66. 单卡推理测量基线", "66_Inference_Performance_Comparison"],
          ["60. Decoder Block 稳定性基准", "60_Decoder_Block_Stability_Benchmark"],
          ["62. 指令微调项目", "62_Instruction_Fine_Tuning_Project"],
          ["67. 量化推理与部署项目", "67_Quantized_Inference_and_Deployment"],
          ["73. 训练性能分析", "73_Training_Performance_Analysis"],
        ],
        map: "2_10_project_asset_map.svg",
      },
    ],
  },
  {
    number: "03",
    folder: "03_Triton_Kernels",
    title: "Triton 算子开发",
    description: "从索引和数据布局起步，用 Triton 实现、调试并测量用于大模型的 GPU 算子。",
    startNote: "先写向量加法，核对索引和尾块掩码，再进入二维布局。",
    firstGroup: "3_1",
    groups: [
      {
        id: "3_1", title: "3.1 编程模型与数据布局",
        description: "把 Triton Program 映射到数据块，用掩码和步长推导读写。",
        startNote: "从向量加法练习 Program ID、索引和尾块掩码。",
        lessons: [
          ["01. Triton Vector Addition", "01_Triton_Vector_Addition"],
          ["02. Triton Layouts and Memory Access", "02_Triton_Layouts_and_Memory_Access"],
        ],
        map: "3_1_learning_path.svg",
      },
      {
        id: "3_2", title: "3.2 常用算子与调优",
        description: "从融合和归约走到矩阵分块，再按测量结果调优。",
        startNote: "用 SwiGLU 看逐元素融合如何减少中间读写。",
        lessons: [
          ["03. Triton Fused SwiGLU", "03_Triton_Fused_SwiGLU"],
          ["04. Triton Fused RMSNorm", "04_Triton_Fused_RMSNorm"],
          ["05. Triton GEMM Tutorial", "05_Triton_GEMM_Tutorial"],
          ["07. Triton Fused Softmax", "07_Triton_Fused_Softmax"],
          ["09. Triton Autotune and Profiling", "09_Triton_Autotune_and_Profiling"],
        ],
        map: "3_2_learning_path.svg",
      },
      {
        id: "3_3", title: "3.3 Attention 与序列计算",
        description: "对照位置变换、注意力计算和解码缓存寻址。",
        startNote: "从融合 RoPE 熟悉位置变换和数据布局。",
        lessons: [
          ["10. Triton Fused RoPE", "10_Triton_Fused_RoPE"],
          ["11. Triton Flash Attention", "11_Triton_Flash_Attention"],
          ["12. Triton Variable-Length GQA", "12_Triton_Variable_Length_GQA"],
          ["13. Triton PagedAttention", "13_Triton_PagedAttention"],
        ],
        map: "3_3_learning_path.svg",
      },
      {
        id: "3_4", title: "3.4 量化与适配器内核",
        description: "分别实现量化、按请求适配器和低精度缓存内核。",
        startNote: "先跟踪量化和反量化如何映射到一个内核。",
        lessons: [
          ["14. Triton Quantization", "14_Triton_Quantization"],
          ["15. Triton Multi-LoRA", "15_Triton_Multi_LoRA"],
          ["16. Triton KV Cache Quantized Decode", "16_Triton_KV_Cache_Quantized_Decode"],
        ],
        map: "3_4_learning_path.svg",
      },
      {
        id: "3_5", title: "3.5 调试、编译与集成",
        description: "按问题选择编译产物检查、内存调试或框架集成。",
        startNote: "可先用 CPU 练习观察图捕获、特化与版本复用。",
        lessons: [
          ["21. Torch Compile Graph Capture and Reuse", "21_Torch_Compile_Graph_Reuse"],
          ["17. Triton Memory Model and Debug", "17_Triton_Memory_Model_and_Debug"],
          ["18. Compilation Artifacts and Execution", "18_Triton_Compilation_Artifacts_and_Execution"],
          ["19. Triton PyTorch Op Integration", "19_Triton_PyTorch_Op_Integration"],
          ["20. Triton Llama3 Block Project", "20_Triton_Llama3_Block_Project"],
        ],
        map: "3_5_learning_path.svg",
      },
    ],
  },
  {
    number: "04",
    folder: "04_CUDA_and_System_Optimization",
    title: "CUDA C++ 与系统优化",
    description: "从线程与访存进入分块计算、运行时和分布式训练，再验证完整调用与选型。",
    startNote: "先建立线程到数据地址的映射，再逐步核对访存和资源。",
    firstGroup: "4_1",
    map: "part04_learning_routes.svg",
    groups: [
      {
        id: "4_1", title: "4.1 CUDA 执行、访存与资源",
        description: "用线程索引建立执行模型，再核对连续访存和片上资源。",
        startNote: "从向量加法写出线程索引及边界判断。",
        lessons: [
          ["01. CUDA Custom Kernel Intro", "01_CUDA_Custom_Kernel_Intro"],
          ["02. CUDA Global Memory Coalescing", "02_CUDA_Global_Memory_Coalescing"],
          ["03. Warp-Level Primitives", "03_Warp_Level_Primitives"],
          ["04. Bank Conflict Deep Dive", "04_Bank_Conflict_Deep_Dive"],
          ["05. Block Resources and Residency", "05_CUDA_Block_Resources_and_Residency"],
        ],
        map: "4_1_execution_memory_paths.svg",
      },
      {
        id: "4_2", title: "4.2 分块计算与数据复用",
        description: "比较共享内存分块、Tensor Core 计算与搬运流水。",
        startNote: "先用共享内存 GEMM 看数据怎样在片上复用。",
        lessons: [
          ["06. CUDA Shared Memory Optimization", "06_CUDA_Shared_Memory_Optimization"],
          ["07. Tensor Core MMA Programming", "07_Tensor_Core_MMA_Programming"],
          ["08. 异步数据预取与 Double Buffering", "08_Async_Data_Prefetch_and_Double_Buffering"],
          ["09. CUDA Async Copy Pipeline", "09_CUDA_Async_Copy_Pipeline"],
        ],
      },
      {
        id: "4_3", title: "4.3 CUDA Runtime 与显存管理",
        description: "按跨流依赖、提交开销和缓冲驻留三个问题选择实验。",
        startNote: "先跟踪数据就绪事件怎样约束跨流执行。",
        lessons: [
          ["10. CUDA Streams and Transfer", "10_PyTorch_CUDA_Streams_and_Transfer"],
          ["11. CUDA Graph and JIT", "11_CUDA_Graph_and_JIT_Compile"],
          ["12. 内存池与显存管理", "12_Memory_Pool_and_VRAM_Management"],
        ],
        map: "4_3_runtime_entry_choices.svg",
      },
      {
        id: "4_4", title: "4.4 分布式训练系统",
        description: "从集合操作入手，再研究通信等待、分片和卸载。",
        startNote: "先用本地进程核对每个 rank 得到的集合结果。",
        lessons: [
          ["13. Distributed Communication Primitives", "13_Distributed_Communication_Primitives"],
          ["14. Ring-AllReduce Deep Dive", "14_Ring_AllReduce_Deep_Dive"],
          ["15. 通信计算重叠高级调度", "15_Communication_Computation_Overlap_Advanced_Scheduling"],
          ["16. DeepSpeed ZeRO Config", "16_DeepSpeed_Zero_Config"],
          ["17. 异构训练：CPU Offload 与 NVMe Offload", "17_Heterogeneous_Training_CPU_Offload_NVMe_Offload"],
        ],
        map: "4_4_communication_state_paths.svg",
      },
      {
        id: "4_5", title: "4.5 实现方式与硬件选型",
        description: "把局部实现收益和硬件报价放回完整工作负载比较。",
        startNote: "先比较 CUDA、Triton 与 PyTorch 的完整调用成本。",
        lessons: [
          ["18. CUDA vs Triton vs PyTorch", "18_CUDA_vs_Triton_vs_PyTorch"],
          ["19. TCO and Hardware Selection", "19_TCO_and_Hardware_Selection"],
        ],
      },
    ],
  },
]
