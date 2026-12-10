import type { DefaultTheme } from 'vitepress/theme'
import { getTopicTask, topicSlug, topicTaskPages, topicTaskPath } from './topic-task-data'

const architecturePath = '/topic_discussion/llm_architecture_evolution/'

const topicTask = (number: number | string, text: string) =>
  `<span class="topic-task-label"><span class="topic-task-number">Task ${number} ·</span> <span class="topic-task-name">${text}</span></span>`

type Lesson = readonly [title: string, page: string]
type Task = number | readonly [title: string, pages: string | readonly Lesson[], number?: number | string]
type LessonGroup = readonly [title: string, pages: readonly Lesson[]]

function taskSidebar(
  folder: string,
  title: string,
  tasks: readonly Task[],
  resources: readonly Lesson[],
  extraGroups: readonly LessonGroup[] = [],
): DefaultTheme.SidebarItem[] {
  const base = '/topic_discussion/' + folder + '/'
  const lesson = (text: string, page: string): DefaultTheme.SidebarItem => ({
    text,
    link: page.startsWith('/') ? page : base + page,
  })
  const group = (text: string, pages: readonly Lesson[]): DefaultTheme.SidebarItem => ({
    text,
    collapsed: true,
    items: pages.map(([name, page]) => lesson(name, page)),
  })

  return [{
    text: `<span class="topic-sidebar-title">${title}</span>`,
    items: [
      { text: '学习首页', link: '/learn/' + topicSlug(folder) },
      lesson('完整专题导读', 'intro'),
      ...tasks.map((entry, index) => {
        if (typeof entry === 'number') {
          const taskPage = getTopicTask(folder, entry)
          if (!taskPage) throw new Error(`Missing Task ${entry} in ${folder}`)
          const chapters = taskPage.reading.map(({ title, href }) => [title, href] as const)
          return {
            ...group(topicTask(entry, taskPage.title), chapters),
            link: topicTaskPath(folder, entry),
          }
        }
        const [label, pages, number] = entry
        const text = topicTask(number ?? index, label)
        return typeof pages === 'string'
          ? lesson(text, pages)
          : group(text, pages)
      }),
      ...extraGroups.map(([label, pages]) => group(label, pages)),
      group('参考资料', resources),
    ],
  }]
}

const labResources: readonly Lesson[] = [
  ['问题链与图册', 'walkthrough'],
  ['判断手册', 'casebook'],
  ['术语表', 'glossary'],
  ['公式索引', 'formula_reference'],
  ['实验环境与预检', 'quickstart'],
  ['实验资产表', 'experiment_assets'],
]

const trainingMechanism = '/topic_discussion/backpropagation_training_mechanism/'

export const scopedTopicSidebars: DefaultTheme.SidebarMulti = {
  '/topic_discussion/inference_optimization/': taskSidebar(
    'inference_optimization',
    '推理优化',
    [0, 1, 2, 3, 4, 5, 6],
    labResources.filter(([, page]) => page !== 'formula_reference'),
    [
      ['扩展阅读', [
        ['分布式推理与并行扩展', '08_distributed_inference_and_parallelism'],
      ]],
      ['教学引擎实践', [
        ['nano-vLLM 请求跟踪', 'nano_vllm_request_walkthrough'],
        ['Mini-SGLang 缓存与执行', 'mini_sglang_cache_scheduling'],
      ]],
    ],
  ),
  [architecturePath]: taskSidebar(
    'llm_architecture_evolution',
    '模型架构演进',
    [0, 1, 2, 3, 4, 5, 6],
    [
      ['架构演进问题链', 'walkthrough'],
      ['问题排查手册', 'casebook'],
      ['术语表', 'glossary'],
      ['实验环境与预检', 'quickstart'],
      ['实验资产表', 'experiment_assets'],
    ],
  ),
  '/topic_discussion/model_architecture_and_training/': taskSidebar(
    'model_architecture_and_training',
    '模型架构与训练',
    [0, 1, 2, 3, 4, 5, 6],
    [
      ['从模型结构到一次训练更新', 'walkthrough'],
      ['模型架构演进', '/learn/llm-architecture-evolution'],
      ['反向传播与训练机制', '/learn/backpropagation-training-mechanism'],
    ],
  ),
  '/topic_discussion/post_training_optimization/': taskSidebar(
    'post_training_optimization',
    '后训练优化',
    [0, 1, 2, 3, 4, 5, 6],
    labResources,
  ),
  '/topic_discussion/performance_optimization/': taskSidebar(
    'performance_optimization',
    '性能优化',
    [0, 1, 2, 3, 4, 5, 6],
    [
      ['测量与诊断方法索引', 'methods/intro'],
      ['测量对象与边界', 'methods/01_why_profiling_matters'],
      ['可重复基线', 'methods/02_reproducible_baseline'],
      ['瓶颈归因', 'methods/05_bottleneck_attribution'],
      ['基准设计与回归验证', 'methods/06_benchmark_design_and_regression_validation'],
      ['从归因到行动', 'methods/07_diagnosis_and_action_decision'],
      ...labResources,
      ['GPU 实验预检', 'gpu_quickstart'],
      ['测量资产表', 'measurement_assets'],
    ],
  ),
  '/topic_discussion/operator_optimization/': taskSidebar(
    'operator_optimization',
    '算子优化',
    [0, 1, 2, 3, 4, 5, 6],
    labResources,
  ),
  [trainingMechanism]: taskSidebar(
    'backpropagation_training_mechanism',
    '反向传播与训练机制',
    [0, 1, 2, 3, 4, 5, 6],
    labResources,
  ),
  '/topic_discussion/quantization_compression/': taskSidebar(
    'quantization_compression',
    '量化与压缩',
    [0, 1, 2, 3, 4, 5, 6],
    [
      ['剪枝、蒸馏与结构稀疏', '07_pruning_distillation_and_structured_sparsity'],
      ...labResources,
    ],
  ),
  '/topic_discussion/communication_parallelism/': taskSidebar(
    'communication_parallelism',
    '通信与并行',
    [0, 1, 2, 3, 4, 5, 6],
    labResources,
  ),
  '/topic_discussion/data_engineering/': taskSidebar(
    'data_engineering',
    '数据工程与模型评测',
    [0, 1, 2, 3, 4, 5, 6],
    labResources.filter(([, page]) => page !== 'quickstart'),
  ),
  '/topic_discussion/deployment_heterogeneous/': taskSidebar(
    'deployment_heterogeneous',
    '模型部署与异构执行',
    [0, 1, 2, 3, 4, 5, 6],
    labResources.filter(([, page]) => page !== 'formula_reference'),
  ),
  '/topic_discussion/agent/': taskSidebar(
    'agent',
    'Agent 基础设施',
    [
      ['智能体全景与核心链路', '00_agent_workload_and_trace'],
      ['轨迹数据生产与验证', '01_agent_trajectory_data'],
      ['沙盒与执行环境', '02_agent_sandbox_environment'],
      ['调度、评估、协议与 Agentic RL', 'walkthrough', '3–6'],
    ],
    [
      ['判断手册', 'casebook'],
      ['术语表', 'glossary'],
      ['实验资产表', 'experiment_assets'],
    ],
  ),
  '/topic_discussion/multimodal/': taskSidebar(
    'multimodal',
    '多模态与视觉推理',
    [
      ['视觉表示与输入身份', '00_visual_representation_cnn_to_vit'],
      ['目标检测', [
        ['检测输出契约', '01_detection_yolo_to_detr'],
        ['实时检测候选', '02_realtime_detr_evolution'],
      ], '1–2'],
      ['视觉语言模型', [
        ['VLM 输入与融合', '03_vlm_architecture_and_input_contract'],
        ['多模态请求状态', '04_vlm_workload_and_cache'],
      ], '3–4'],
      ['关键路径归因', '05_multimodal_profiling_and_deployment', 5],
      ['候选交付决策', '06_multimodal_delivery_decision', 6],
    ],
    [
      ['问题链与图册', 'walkthrough'],
      ['判断手册', 'casebook'],
      ['术语表', 'glossary'],
      ['实验资产表', 'experiment_assets'],
    ],
  ),
}

export const taskPageSidebars = Object.fromEntries(
  [...new Set(topicTaskPages.map(task => task.folder))].map(folder => [
    `/learn/${topicSlug(folder)}/`,
    scopedTopicSidebars[`/topic_discussion/${folder}/`],
  ]),
)
