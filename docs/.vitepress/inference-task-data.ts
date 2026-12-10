import type { TopicTask } from './topic-task-data'

const topic = '/topic_discussion/inference_optimization/'
const part02 = '/02_PyTorch_Algorithms/'

export const inferenceTasks: readonly TopicTask[] = [
  {
    number: 0,
    title: '请求链路与测量基线',
    goal: '同一条请求的排队、首词元、后续输出和结束都有自己的时间边界。这里把它们放在一条时间线上。',
    reading: [{
      title: '01 · 请求链路与指标',
      href: topic + '01_request_path_and_metrics.html',
      description: '正文跟踪请求从到达到结束，解释首词元前的等待和生成中的停顿分别发生在哪里。',
    }],
    practice: [
      {
        title: 'Part 02 · 请求生命周期练习',
        href: part02 + 'INF-REQUEST-LIFECYCLE_Inference_Request_Lifecycle.html',
        description: '模拟事件覆盖正常完成、取消和超时。练习区分哪些时间戳能用于计算延迟和生成间隔。',
      },
      {
        title: 'Part 02 · 单卡推理测量基线',
        href: part02 + '66_Inference_Performance_Comparison.html',
        description: 'CPU 练习核对已有的流式客户端记录，区分内容块返回和请求结束。可选的 GPU 实验采集真实单卡基线。',
      },
    ],
    optional: [{
      title: 'nano-vLLM 请求入口',
      href: topic + 'nano_vllm_request_walkthrough.html#request-entry',
      description: '源码说明请求如何进入引擎队列。',
    }],
    completion: '一份基线记录包含请求工作量、时间边界、输出和失败状态，能够说明哪些样本参与每项统计。',
  },
  {
    number: 1,
    title: '模型前向与计算执行',
    goal: '同一个解码器在预填充和逐词元生成时处理的输入形状不同，计算、读写和调用开销也会变化。',
    reading: [{
      title: '02 · 模型前向与计算执行',
      href: topic + '02_prefill_and_attention_kernel.html',
      description: '正文对照注意力、前馈和专家执行，说明分块、融合与图重放分别影响哪部分开销。',
    }],
    practice: [{
      title: 'Part 02 · 推理融合与后端分派',
      href: part02 + 'INF-EXECUTION-DISPATCH_Inference_Fusion_and_Backend_Dispatch.html',
      description: '练习比较不同执行路径的输出、首次准备成本和重复调用耗时，解释短任务与长期复用为什么会有不同取舍。',
    }],
    optional: [{
      title: 'Part 02 · FlashAttention 模拟',
      href: part02 + '20_FlashAttention_Sim.html',
      description: '分块练习展示怎样累计 Softmax 状态，避免保存完整注意力分数矩阵。',
    }],
    completion: '同输入的执行对照能说明实际走了哪条路径、输出是否一致，以及收益来自读写减少还是调用开销变化。',
  },
  {
    number: 2,
    title: '解码与投机验证',
    goal: '投机解码可以一次提出多个候选词元，但生成草稿、验证和回退本身也需要时间。',
    reading: [{
      title: '03 · 解码策略',
      href: topic + '03_decoding_strategies.html',
      description: '正文用普通生成作对照，解释候选词元怎样接受、修正和提交，以及提前停止怎样影响结果。',
    }],
    practice: [{
      title: 'Part 02 · 投机解码',
      href: part02 + '23_Speculative_Decoding.html',
      description: '练习展示草稿与目标模型的对照过程，便于观察一轮验证中哪些候选被接受。',
    }],
    optional: [{
      title: 'Part 02 · 投机解码机制选型基准',
      href: part02 + '68_Speculative_Decoding_Benchmark.html',
      description: '基准把草稿、验证和回退耗时放在同一份请求记录里，对比最终提交的词元数。',
    }],
    completion: '一轮生成对照能区分候选长度、实际提交量和验证耗时，说明候选为何可能节省或增加时间。',
  },
  {
    number: 3,
    title: 'KV Cache 复用',
    goal: 'KV Cache 随请求增长。分页、回收和前缀匹配决定了历史状态占用多少空间、可以复用多少。',
    reading: [{
      title: '04 · KV Cache 表示、管理与复用',
      href: topic + '04_kv_cache_lifecycle_and_reuse.html',
      description: '正文把逻辑词元、物理块和引用关系连起来，说明缓存不足时驱逐、换出或重算各有什么代价。',
    }],
    practice: [
      {
        title: 'Part 02 · KV Cache 生命周期与容量控制',
        href: part02 + '37_KV_Cache_Lifecycle_and_Capacity_Control.html',
        description: '练习按请求状态追踪块的分配、引用和回收，比较容量不足时几种处理方式的开销。',
      },
      {
        title: 'Part 02 · 前缀缓存基准',
        href: part02 + '69_Prefix_Caching_Benchmark.html',
        description: '基准在有无前缀复用的条件下比较驻留块、复用词元和首词元延迟。',
      },
    ],
    completion: '一组记录能对应上缓存容量、前缀命中和实际复用量，并解释复用有没有减少重复计算或等待。',
  },
  {
    number: 4,
    title: '连续批处理与调度',
    goal: '每轮执行都要选择哪些请求进入批次，以及新增输入和后续生成各占多少执行预算。',
    reading: [{
      title: '05 · 服务预算、连续批处理与阶段调度',
      href: topic + '05_serving_scheduling_and_pd.html',
      description: '正文比较固定批次、连续组批和分块预填充，说明队列、缓存余量与请求等待怎样相互影响。',
    }],
    practice: [{
      title: 'Part 02 · 连续批处理',
      href: part02 + 'INF-CONTINUOUS-BATCHING_Continuous_Batching.html',
      description: '练习用一组请求跟踪完成、补位和继续生成，展示批次成员怎样在轮次之间变化。',
    }],
    optional: [{
      title: 'Part 02 · 推理服务调度基准',
      href: part02 + '70_Serving_Scheduler_Benchmark.html',
      description: '在同一请求条件下比较服务策略，观察长短请求的等待、吞吐和延迟。',
    }],
    completion: '一份调度对照能说明每轮接纳了哪些请求、为什么有请求继续等待、改动有没有改善目标指标。',
  },
  {
    number: 5,
    title: '低精度推理',
    goal: '权重读取、激活计算和 KV 容量是不同的问题。量化对象不同，执行路径和误差验证也不同。',
    reading: [{
      title: '06 · 量化推理与部署',
      href: topic + '06_quantized_inference_and_deployment.html',
      description: '正文区分权重产物、运行时低精度计算和 KV 状态，说明各自需要观察的加载、转换与实际执行。',
    }],
    choices: [
      {
        title: '权重 · Part 02 GPTQ 与 AWQ',
        href: part02 + '40_GPTQ_and_AWQ_Weight_Quantization.html',
        description: '适合权重读取或驻留受限的情况，内容比较低比特权重的表示与误差。',
      },
      {
        title: '激活和计算 · Part 02 FP8 执行路径',
        href: part02 + '41_FP8_Runtime_Low_Precision_Paths.html',
        description: '适合关注实际计算精度和加速的情况，内容对照缩放、计算路径与回退。',
      },
      {
        title: 'KV Cache · Part 02 KV Cache 量化',
        href: part02 + '54_KV_Cache_Quantization_Strategies.html',
        description: '适合上下文或并发受缓存容量限制的情况，内容比较缓存体积与读取恢复代价。',
      },
    ],
    completion: '对照记录能说明量化了什么、后端实际是否走低精度路径，以及质量、延迟或容量发生了怎样的变化。',
  },
  {
    number: 6,
    title: '端到端复测与决策',
    goal: '局部内核或单个请求变快，只是候选证据。整套配置能否采用，还取决于目标负载下的质量、延迟和资源开销。',
    reading: [{
      title: '07 · 端到端基准与决策',
      href: topic + '07_benchmark_and_decision.html',
      description: '正文说明基线与候选怎样配对、为什么要区分冷启动与稳态，以及哪些条件决定采用、调整或拒绝。',
    }],
    practice: [{
      title: 'Part 02 · 单卡推理部署与后端对比',
      href: part02 + '72_Multi_Model_Deployment_Comparison.html',
      description: '项目在统一条件下比较单卡部署与后端，记录实际后端和目标负载表现。',
    }],
    optional: [{
      title: '08 · 分布式推理与并行扩展',
      href: topic + '08_distributed_inference_and_parallelism.html',
      description: '需要突破单实例容量或吞吐时，这一章对照实例复制与跨卡切分的不同代价。',
    }],
    completion: '完整记录包括配对条件、质量和服务指标、资源预算及采用理由，能说明结论适用于什么负载。',
  },
]
