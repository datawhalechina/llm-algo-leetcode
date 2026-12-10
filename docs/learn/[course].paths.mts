import { defineRoutes } from 'vitepress'
import { groupRoute, partRoute, parts } from '../.vitepress/course-landing-data'

interface Entry {
  title: string
  href: string
  description?: string
}

interface Landing {
  section: string
  title: string
  description: string
  parent?: Entry
  start: Entry
  startInHero?: boolean
  intro: string
  introLabel: string
  nextTitle: string
  next: Entry[]
  resources: Entry[]
  map?: { src: string; alt: string; caption: string }
}

const cpuGuide = { title: 'CPU 环境与 Notebook 启动', href: '/guide.html#base-cpu' }
const operatorEnvironment = {
  title: 'GPU 与算子实验环境',
  href: '/topic_discussion/operator_optimization/quickstart.html',
}

function learningMap(folder: string, file: string | undefined, title: string, caption: string) {
  return file ? { src: `/${folder}/${file}`, alt: `${title}学习地图`, caption } : undefined
}

function route(course: string, landing: Landing) {
  return { params: { course, landing } }
}

export default defineRoutes({
  watch: ['../.vitepress/course-landing-data.ts'],
  paths() {
    return parts.flatMap((part) => {
      const section = `Part ${part.number}`
      const courseRoute = partRoute(part.number)
      const parent = { title: section, href: `/learn/${courseRoute}.html` }
      const recommendedGroup = part.groups.find(group => group.id === part.firstGroup)
      if (!recommendedGroup) throw new Error(`Missing starting group for ${section}`)
      const resources = [cpuGuide]
      if (part.number === '02') {
        resources.push({ title: '项目结果与证据说明', href: '/part02_result_assets.html' })
      }
      if (part.number === '03' || part.number === '04') resources.push(operatorEnvironment)

      const partPage = route(courseRoute, {
        section,
        title: part.title,
        description: part.description,
        start: {
          title: recommendedGroup.title,
          href: `/learn/${groupRoute(recommendedGroup.id)}.html`,
          description: part.startNote,
        },
        intro: `/${part.folder}/intro.html`,
        introLabel: '查看完整 Part 导读',
        nextTitle: '更多学习组',
        next: part.groups.filter(group => group !== recommendedGroup).map(group => ({
          title: group.title,
          href: `/learn/${groupRoute(group.id)}.html`,
          description: group.description,
        })),
        resources,
        map: learningMap(part.folder, part.map, part.title, '查看各学习组的关系，以及遇到知识缺口时可以回查的内容。'),
      })

      const groupPages = part.groups.map(group => {
        const [start, ...next] = group.lessons.map(([title, file]) => ({
          title,
          href: `/${part.folder}/${file}.html`,
        }))
        return route(groupRoute(group.id), {
          section,
          title: group.title,
          parent,
          description: group.description,
          start: { ...start, description: group.startNote },
          startInHero: true,
          intro: `/${part.folder}/${group.id}.html`,
          introLabel: '查看完整组内导读',
          nextTitle: '本组学习入口',
          next,
          resources,
          map: learningMap(part.folder, group.map, group.title, '完整小节、依赖关系和建议顺序见组内导读。'),
        })
      })

      return [partPage, ...groupPages]
    })
  },
  transformPageData({ params }) {
    return { title: params?.landing.title, description: params?.landing.description }
  },
})
