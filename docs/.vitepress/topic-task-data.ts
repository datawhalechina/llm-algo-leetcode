import { performanceTasks } from './performance-task-data'
import { inferenceTasks } from './inference-task-data'
import { postTrainingTasks } from './post-training-task-data'

export interface TaskEntry {
  title: string
  href: string
  description?: string
}

export interface TopicTask {
  number: number
  title: string
  goal: string
  reading: readonly [TaskEntry, ...TaskEntry[]]
  practice?: readonly TaskEntry[]
  choices?: readonly TaskEntry[]
  optional?: readonly TaskEntry[]
  completion: string
  next?: TaskEntry
}

interface TopicTaskPage extends TopicTask {
  folder: string
  topicTitle: string
}

export const topicSlug = (folder: string) => folder.replaceAll('_', '-')
export const topicTaskPath = (folder: string, number: number) =>
  `/learn/${topicSlug(folder)}/task-${number}`

export const topicTaskHref = (folder: string, number: number) => topicTaskPath(folder, number) + '.html'

export const topicTaskPages: readonly TopicTaskPage[] = [
  ...performanceTasks.map(task => ({ ...task, folder: 'performance_optimization', topicTitle: '性能优化' })),
  ...inferenceTasks.map(task => ({ ...task, folder: 'inference_optimization', topicTitle: '推理优化' })),
  ...postTrainingTasks.map(task => ({ ...task, folder: 'post_training_optimization', topicTitle: '后训练优化' })),
  {
    folder: 'operator_optimization',
    topicTitle: '算子优化',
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
    next: {
      title: '下一步 · 图编译与融合',
      href: '/topic_discussion/operator_optimization/02_graph_compilation_and_fusion.html',
    },
  },
  {
    folder: 'llm_architecture_evolution',
    topicTitle: '模型架构演进',
    number: 0,
    title: '解码器与架构基线',
    goal: '三篇正文沿同一次解码器前向展开，解释词元编号怎样一步步变成下一词元的预测。',
    reading: [
      {
        title: '01 · 仅解码器主干',
        href: '/topic_discussion/llm_architecture_evolution/01_transformer_decoder.html',
        description: '从整体看解码器的输入、各层隐状态和最后给出的词表分数。',
      },
      {
        title: '02 · 分词与输入表示',
        href: '/topic_discussion/llm_architecture_evolution/02_tokenization_embedding.html',
        description: '回到前向的输入端，解释分词、词元编号和嵌入向量怎样接在一起。',
      },
      {
        title: '06 · Transformer 块与残差',
        href: '/topic_discussion/llm_architecture_evolution/06_block_residual_path.html',
        description: '放大到一个 Transformer 块，分别看注意力和前馈网络产生的结果怎样加回隐状态。',
      },
    ],
    practice: [{
      title: 'Part 02 · LLaMA3 Block',
      href: '/02_PyTorch_Algorithms/05_LLaMA3_Block_Tutorial.html',
      description: 'Notebook 把注意力、前馈网络和残差放进同一个 Block，展示每部分的输入输出怎样衔接。',
    }],
    completion: '一次完整的前向记录能把词元嵌入、注意力、前馈网络和两次残差更新连起来。',
    next: {
      title: '下一步 · 注意力与 KV 表示',
      href: '/topic_discussion/llm_architecture_evolution/04_attention_evolution.html',
    },
  },
  {
    folder: 'quantization_compression',
    topicTitle: '量化与压缩',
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
    folder: 'quantization_compression',
    topicTitle: '量化与压缩',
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
    next: {
      title: '下一步 · 校准与误差验证',
      href: '/topic_discussion/quantization_compression/02_ptq_and_qat_timing.html',
    },
  },
]

export function getTopicTask(folder: string, number: number | string) {
  return topicTaskPages.find(task => task.folder === folder && task.number === number)
}

export function topicTaskEntry(folder: string, number: number, description?: string): TaskEntry {
  const task = getTopicTask(folder, number)
  if (!task) throw new Error(`Missing Task ${number} in ${folder}`)
  return {
    title: `Task ${number} · ${task.title}`,
    href: topicTaskHref(folder, number),
    description: description ?? task.goal,
  }
}

export function getNextTopicTask(task: TopicTaskPage): TaskEntry | undefined {
  const next = getTopicTask(task.folder, task.number + 1)
  if (next) {
    return { title: `下一任务 · ${next.title}`, href: topicTaskHref(next.folder, next.number) }
  }
  return task.next
}
