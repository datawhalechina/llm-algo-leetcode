import { multimodalTasks } from './multimodal-task-data'
import { agentTasks } from './agent-task-data'
import { deploymentTasks } from './deployment-task-data'
import { dataEngineeringTasks } from './data-engineering-task-data'
import { communicationTasks } from './communication-task-data'
import { backpropagationTasks } from './backpropagation-task-data'
import { quantizationTasks } from './quantization-task-data'
import { architectureEvolutionTasks } from './architecture-evolution-task-data'
import { architectureTrainingTasks } from './architecture-training-task-data'
import { operatorTasks } from './operator-task-data'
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
  ...operatorTasks.map(task => ({ ...task, folder: 'operator_optimization', topicTitle: '算子优化' })),
  ...architectureTrainingTasks.map(task => ({ ...task, folder: 'model_architecture_and_training', topicTitle: '模型架构与训练' })),
  ...architectureEvolutionTasks.map(task => ({ ...task, folder: 'llm_architecture_evolution', topicTitle: '模型架构演进' })),
  ...quantizationTasks.map(task => ({ ...task, folder: 'quantization_compression', topicTitle: '量化与压缩' })),
  ...backpropagationTasks.map(task => ({ ...task, folder: 'backpropagation_training_mechanism', topicTitle: '反向传播与训练机制' })),
  ...communicationTasks.map(task => ({ ...task, folder: 'communication_parallelism', topicTitle: '通信与并行' })),
  ...dataEngineeringTasks.map(task => ({ ...task, folder: 'data_engineering', topicTitle: '数据工程与模型评测' })),
  ...deploymentTasks.map(task => ({ ...task, folder: 'deployment_heterogeneous', topicTitle: '模型部署与异构执行' })),
  ...agentTasks.map(task => ({ ...task, folder: 'agent', topicTitle: '智能体基础设施' })),
  ...multimodalTasks.map(task => ({ ...task, folder: 'multimodal', topicTitle: '多模态与视觉推理' })),
  ...inferenceTasks.map(task => ({ ...task, folder: 'inference_optimization', topicTitle: '推理优化' })),
  ...postTrainingTasks.map(task => ({ ...task, folder: 'post_training_optimization', topicTitle: '后训练优化' })),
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
