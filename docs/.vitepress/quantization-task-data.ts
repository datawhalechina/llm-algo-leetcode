import type { TopicTask } from './topic-task-data'

export const quantizationTasks: readonly TopicTask[] = [
  {
    number: 0,
    title: '量化对象与目标',
    goal: '同样叫量化，压缩权重、激活或 KV Cache 解决的是不同的资源问题。这个任务介绍量化对象和可接受的误差。',
    reading: [{
      title: '第 01 章 · 量化对象与目标',
      href: '/topic_discussion/quantization_compression/01_quantization_object_and_error.html#task-0-quantization-objects',
      description: '这一节比较权重、激活、训练状态和 KV Cache 的存留时间，并说明压缩它们分别可能影响哪些开销。',
    }],
    optional: [{
      title: 'Part 01 · 数据类型与精度',
      href: '/01_Hardware_Math_and_Systems/01_Data_Types_and_Precision.html',
      description: '介绍位宽、数值范围和精度的关系，是理解量化误差时可回查的基础。',
    }],
    completion: '一份量化问题定义包含具体负载、量化对象、希望节省的资源，以及可以接受的误差。',
  },
  {
    number: 1,
    title: '数值表示与粒度',
    goal: '给同一组权重换一种缩放方式，恢复后的数值和需要保存的参数都会变。这个任务比较这两项代价。',
    reading: [{
      title: '第 01 章 · 量化映射',
      href: '/topic_discussion/quantization_compression/01_quantization_object_and_error.html#task-1-quantization-granularity',
      description: '这一节解释浮点数怎样映射到整数，以及缩放因子和零点由多少个数共享。',
    }],
    practice: [{
      title: 'Part 02 · W8A16 量化',
      href: '/02_PyTorch_Algorithms/25_Quantization_W8A16.html',
      description: '练习对同一组权重比较逐张量、逐通道和逐组量化，结果列出恢复误差和量化参数占用的字节。',
    }],
    completion: '同一组权重的对照结果包含量化粒度、恢复误差和额外参数占用。',
  },
  {
    number: 2,
    title: "校准范围、裁剪与误差验证",
    goal: "位宽固定以后，选择怎样的数值范围会改变舍入与饱和误差。校准样本需要代表最终使用的输入。",
    reading: [
      {
        title: "校准协议与 PTQ／QAT 分流",
        href: "/topic_discussion/quantization_compression/02_ptq_and_qat_timing.html",
        description: "正文解释怎样采集校准统计、验证量化参数，以及何时考虑训练辅助。",
      },
    ],
    practice: [
      {
        title: "Part 02 · 量化校准范围与裁剪",
        href: "/02_PyTorch_Algorithms/52_Quantization_Calibration_and_Error.html",
        description: "练习用相同样本比较几种裁剪范围，观察不同误差怎样此消彼长。",
      },
    ],
    completion: "校准记录包含所用样本、候选范围、舍入与裁剪误差及独立验证结果。",
  },
  {
    number: 3,
    title: "低比特适配与训练辅助量化",
    goal: "低显存微调和让模型适应量化误差是两个不同目标。前者可以用 QLoRA，后者可以用 QAT。",
    reading: [
      {
        title: "低比特训练适配",
        href: "/topic_discussion/quantization_compression/03_low_bit_training_adaptation.html",
        description: "正文区分冻结低比特基座、训练适配器和量化感知训练的职责。",
      },
    ],
    choices: [
      {
        title: "低显存微调 · QLoRA",
        href: "/02_PyTorch_Algorithms/26_QLoRA_and_4bit_Quantization.html",
        description: "练习把低比特基座和适配器放在同一层，核对各自的参数和执行精度。",
      },
      {
        title: "量化感知训练 · QAT",
        href: "/02_PyTorch_Algorithms/QUANT-QAT_Quantization_Aware_Training.html",
        description: "练习比较伪量化前后模型怎样适应表示误差。",
      },
    ],
    completion: "训练对照说明需要更新的参数、模拟或执行的精度以及质量和显存条件。",
  },
  {
    number: 4,
    title: "推理量化与位宽分配",
    goal: "权重、激活、计算和 KV Cache 在不同阶段使用，适用的量化粒度和执行要求也不同。",
    reading: [
      {
        title: "权重量化与压缩",
        href: "/topic_discussion/quantization_compression/04_weight_only_compression.html",
        description: "正文对照权重量化的误差来源，以及权重恢复怎样进入矩阵乘。",
      },
      {
        title: "FP8 与 KV Cache 量化",
        href: "/topic_discussion/quantization_compression/05_fp8_and_kv_cache_quantization.html",
        description: "正文区分运行期计算格式和历史缓存的表示。",
      },
    ],
    choices: [
      {
        title: "权重 · GPTQ 与 AWQ",
        href: "/02_PyTorch_Algorithms/40_GPTQ_and_AWQ_Weight_Quantization.html",
        description: "对应主要受权重读取或驻留限制的情况。",
      },
      {
        title: "计算 · FP8 执行",
        href: "/02_PyTorch_Algorithms/41_FP8_Runtime_Low_Precision_Paths.html",
        description: "对应关心激活和计算实际精度的情况。",
      },
      {
        title: "缓存 · KV Cache 量化",
        href: "/02_PyTorch_Algorithms/54_KV_Cache_Quantization_Strategies.html",
        description: "对应长上下文或并发受历史状态限制的情况。",
      },
    ],
    completion: "一份推理候选记录说明各对象的精度、目标后端、误差与预期资源收益。",
  },
  {
    number: 5,
    title: "检查量化文件与实际运行精度",
    goal: "压缩后的文件大小只是一个结果。能否加载、配置是否匹配、目标后端实际用了什么执行路径，需要分别核对。",
    reading: [
      {
        title: "第 06 章 · 检查模型文件与运行精度",
        href: "/topic_discussion/quantization_compression/06_deployment_and_benchmark_decision.html#task5-验证产物与真实执行路径",
        description: "这一小节解释怎样区分权重包、适配器和运行时配置的验证。",
      },
    ],
    practice: [
      {
        title: "Part 02 · 量化产物评估",
        href: "/02_PyTorch_Algorithms/82_Quantization_Artifact_Evaluation_Project.html",
        description: "项目核对权重来源、加载能力及质量，形成可用于后续比较的记录。",
      },
    ],
    completion: "能说清用了哪份量化权重和哪套后端配置，并从运行日志确认是否走了低精度计算。如果发生回退，能指出触发原因。",
  },
  {
    number: 6,
    title: "按工作负载作出决策",
    goal: "量化收益取决于目标负载。相同的低精度配置可能省下显存，也可能因转换或后端回退增加延迟。",
    reading: [
      {
        title: "第 06 章 · 按负载作出决策",
        href: "/topic_discussion/quantization_compression/06_deployment_and_benchmark_decision.html#task6-在固定工作负载中作出决策",
        description: "这一小节把已通过执行验证的候选放回训练或推理负载中比较。",
      },
    ],
    choices: [
      {
        title: "训练分支 · QLoRA 选型",
        href: "/02_PyTorch_Algorithms/65_QLoRA_Selection_Project.html",
        description: "项目在固定训练任务下比较质量、显存和可用容量。",
      },
      {
        title: "推理分支 · 量化服务 Profile",
        href: "/02_PyTorch_Algorithms/83_Quantized_Serving_Profile_Benchmark.html",
        description: "项目在固定请求下对比质量、延迟、吞吐和容量。",
      },
    ],
    completion: "能在同一批请求下比较量化前后的输出质量、耗时和显存，并说明哪种配置适合这批请求。",
  },
]
