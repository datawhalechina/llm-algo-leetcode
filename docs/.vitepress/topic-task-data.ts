import { agentTasks } from './agent-task-data'
import { architectureEvolutionTasks } from './architecture-evolution-task-data'
import { architectureTrainingTasks } from './architecture-training-task-data'
import { backpropagationTasks } from './backpropagation-task-data'
import { communicationTasks } from './communication-task-data'
import { dataEngineeringTasks } from './data-engineering-task-data'
import { deploymentTasks } from './deployment-task-data'
import { inferenceTasks } from './inference-task-data'
import { multimodalTasks } from './multimodal-task-data'
import { operatorTasks } from './operator-task-data'
import { performanceTasks } from './performance-task-data'
import { postTrainingTasks } from './post-training-task-data'
import { quantizationTasks } from './quantization-task-data'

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
  ...multimodalTasks.map(task => ({ ...task, folder: 'multimodal', topicTitle: '多模态与视觉推理' })),
  ...agentTasks.map(task => ({ ...task, folder: 'agent', topicTitle: '智能体基础设施' })),
  ...deploymentTasks.map(task => ({ ...task, folder: 'deployment_heterogeneous', topicTitle: '模型部署与异构执行' })),
  ...dataEngineeringTasks.map(task => ({ ...task, folder: 'data_engineering', topicTitle: '数据工程与模型评测' })),
  ...communicationTasks.map(task => ({ ...task, folder: 'communication_parallelism', topicTitle: '通信与并行' })),
  ...backpropagationTasks.map(task => ({ ...task, folder: 'backpropagation_training_mechanism', topicTitle: '反向传播与训练机制' })),
  ...quantizationTasks.map(task => ({ ...task, folder: 'quantization_compression', topicTitle: '量化与压缩' })),
  ...architectureEvolutionTasks.map(task => ({ ...task, folder: 'llm_architecture_evolution', topicTitle: '模型架构演进' })),
  ...architectureTrainingTasks.map(task => ({ ...task, folder: 'model_architecture_and_training', topicTitle: '模型架构与训练' })),
  ...operatorTasks.map(task => ({ ...task, folder: 'operator_optimization', topicTitle: '算子优化' })),
  ...performanceTasks.map(task => ({ ...task, folder: 'performance_optimization', topicTitle: '性能优化' })),
  ...inferenceTasks.map(task => ({ ...task, folder: 'inference_optimization', topicTitle: '推理优化' })),
  ...postTrainingTasks.map(task => ({ ...task, folder: 'post_training_optimization', topicTitle: '后训练优化' })),
]

export function getTopicTasks(folder: string) {
  return topicTaskPages.filter(task => task.folder === folder).sort((a, b) => a.number - b.number)
}

export function getTopicTask(folder: string, number: number) {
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

export function topicTaskSections(folder: string) {
  const entries = getTopicTasks(folder)
    .filter(task => task.number > 0)
    .map(task => topicTaskEntry(folder, task.number))

  return [{ title: '学习路线', entries }]
}

export function getNextTopicTask(task: TopicTaskPage): TaskEntry | undefined {
  const next = getTopicTask(task.folder, task.number + 1)
  if (next) {
    return { title: `下一任务 · ${next.title}`, href: topicTaskHref(next.folder, next.number) }
  }
}

function crossTopicPath(task: TopicTaskPage, href: string) {
  const path = href.split(/[?#]/, 1)[0]
  if (path.startsWith('/topic_discussion/') && !path.startsWith(`/topic_discussion/${task.folder}/`)) {
    return path
  }
}

export function withTaskReturn(task: TopicTaskPage, entry: TaskEntry): TaskEntry {
  if (!crossTopicPath(task, entry.href)) return entry

  const anchor = entry.href.indexOf('#')
  const target = anchor === -1 ? entry.href : entry.href.slice(0, anchor)
  const fragment = anchor === -1 ? '' : entry.href.slice(anchor)
  const query = new URLSearchParams({ fromTask: topicTaskHref(task.folder, task.number) })
  return { ...entry, href: target + (target.includes('?') ? '&' : '?') + query + fragment }
}

export function getTaskReturn(query: string, relativePath: string) {
  const source = new URLSearchParams(query).get('fromTask')
  if (!source) return

  const task = topicTaskPages.find(task => topicTaskHref(task.folder, task.number) === source)
  if (!task) return

  const path = '/' + relativePath.replace(/\.md$/, '.html')
  const entries = [...task.reading, ...(task.practice ?? []), ...(task.choices ?? []), ...(task.optional ?? [])]
  if (entries.some(entry => crossTopicPath(task, entry.href) === path)) {
    return { href: source, number: task.number, topicTitle: task.topicTitle }
  }
}
