import { defineRoutes } from 'vitepress'
import { getNextTopicTask, topicSlug, topicTaskPages } from '../../.vitepress/topic-task-data'
import type { TaskEntry } from '../../.vitepress/topic-task-data'

export default defineRoutes({
  watch: [
    '../../.vitepress/topic-task-data.ts',
    '../../.vitepress/inference-task-data.ts',
    '../../.vitepress/post-training-task-data.ts',
  ],
  paths() {
    return topicTaskPages.map(task => {
      const topic = topicSlug(task.folder)
      const [start, ...remaining] = task.reading
      const sections: { title: string; entries: readonly TaskEntry[] }[] = []
      if (remaining.length) sections.push({ title: '正文续篇', entries: remaining })
      if (task.practice?.length) sections.push({ title: '练习', entries: task.practice })
      if (task.choices?.length) sections.push({ title: '按情况选择', entries: task.choices })
      if (task.optional?.length) sections.push({ title: '参考资料', entries: task.optional })

      const next = getNextTopicTask(task)
      return {
        params: {
          topic,
          task: 'task-' + task.number,
          landing: {
            section: task.topicTitle,
            title: `Task ${task.number} · ${task.title}`,
            description: task.goal,
            start,
            startLabel: '正文',
            intro: `/learn/${topic}.html`,
            introLabel: '查看专题首页',
            sections,
            completion: task.completion,
            resourceLabel: '任务导航',
            resources: [
              { title: '返回专题导读', href: `/topic_discussion/${task.folder}/intro.html` },
              ...(next ? [next] : []),
            ],
          },
        },
      }
    })
  },
  transformPageData({ params }) {
    return { title: params?.landing.title, description: params?.landing.description }
  },
})
