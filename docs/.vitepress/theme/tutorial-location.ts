import type { DefaultTheme } from 'vitepress/theme'
import { groupRoute, partRoute, parts } from '../course-landing-data'
import { topicSlug, topicTaskPages, topicTaskPath } from '../topic-task-data'

interface LocationLink {
  label: string
  href: string
}

interface TutorialLocation {
  label: string
  ancestors: LocationLink[]
}

const normalize = (path: string) => path.replace(/\.(?:md|html)$/, '')
const partIndex = { label: '按 Part 学习', href: '/#按-part-学习' }
const topicIndex = { label: '专题总览', href: '/learn/topics.html' }
const projectFolder = '/05_Integrated_Projects_and_Decisions/'

function containsPage(item: DefaultTheme.SidebarItem, path: string): boolean {
  return (item.link !== undefined && normalize(item.link) === path) ||
    (item.items?.some(child => containsPage(child, path)) ?? false)
}

export function tutorialLocation(
  relativePath: string,
  sidebars: DefaultTheme.SidebarMulti,
): TutorialLocation | undefined {
  const path = normalize('/' + relativePath)
  const task = topicTaskPages.find(task => topicTaskPath(task.folder, task.number) === path)
  if (task) {
    return {
      label: `${task.topicTitle} / Task ${task.number}`,
      ancestors: [topicIndex, { label: task.topicTitle, href: `/learn/${topicSlug(task.folder)}.html` }],
    }
  }

  const part = parts.find(({ folder, number, groups }) =>
    path.startsWith('/' + folder + '/') || path === '/learn/' + partRoute(number) ||
    groups.some(group => path === '/learn/' + groupRoute(group.id)),
  )
  if (part) {
    const base = '/' + part.folder + '/'
    const partLabel = 'Part ' + part.number
    const partHref = '/learn/' + partRoute(part.number)
    const ancestors = [partIndex]
    if (path !== partHref) {
      ancestors.push({ label: partLabel + ' · ' + part.title, href: partHref + '.html' })
    }

    const sidebar = sidebars[base]?.[0]?.items
    const group = part.groups.find(({ id, lessons }) => {
      const href = '/learn/' + groupRoute(id)
      const section = sidebar?.find(item => item.items?.some(child => child.link === href))
      return path === href || path === base + id || lessons.some(([, file]) => path === base + file) ||
        (section !== undefined && containsPage(section, path))
    })
    if (!group) return { label: partLabel, ancestors }

    const groupHref = '/learn/' + groupRoute(group.id)
    if (path !== groupHref) ancestors.push({ label: group.title, href: groupHref + '.html' })
    return { label: partLabel + ' / ' + group.id.replace('_', '.'), ancestors }
  }

  if (path.startsWith(projectFolder)) {
    const overview = projectFolder + 'intro'
    const ancestors = [partIndex]
    if (path !== overview) ancestors.push({ label: 'Part 05 项目总览', href: overview + '.html' })

    const key = Object.keys(sidebars)
      .filter(key => key !== projectFolder && key.startsWith(projectFolder))
      .find(key => key.endsWith('/') ? path.startsWith(key) : path === normalize(key))
    const project = key && sidebars[key]?.[0]
    const entry = project && project.items?.[1]?.link
    if (project && entry) {
      const label = project.text ?? '项目入口'
      if (path !== entry) ancestors.push({ label, href: entry + '.html' })
      return { label: 'Part 05 / ' + label, ancestors }
    }
    return { label: 'Part 05', ancestors }
  }

  for (const [base, [section]] of Object.entries(sidebars)) {
    if (!base.startsWith('/topic_discussion/') || !base.endsWith('/')) continue
    const href = section?.items?.[0]?.link
    if (!href || !section.text || (!path.startsWith(base) && path !== href)) continue
    const label = section.text.replace(/<[^>]*>/g, '')
    const ancestors = [topicIndex]
    if (path !== href) ancestors.push({ label, href: href + '.html' })

    const methods = '/topic_discussion/performance_optimization/methods/'
    if (path.startsWith(methods)) {
      if (path !== methods + 'intro') {
        ancestors.push({ label: '性能分析方法', href: methods + 'intro.html' })
      }
      return { label: label + ' / 分析方法', ancestors }
    }
    return { label, ancestors }
  }

  if (path.startsWith('/topic_discussion/') && path !== '/topic_discussion/intro') {
    return { label: '专题资料', ancestors: [topicIndex] }
  }
}
