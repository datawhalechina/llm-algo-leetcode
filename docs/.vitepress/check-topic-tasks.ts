import { existsSync, readFileSync } from 'node:fs'
import { join } from 'node:path'
import { getNextTopicTask, getTopicTasks, topicSlug, topicTaskHref, topicTaskPages, withTaskReturn } from './topic-task-data'

export function checkTopicTasks(outDir: string, base: string) {
  const html = new Map<string, string>()
  const failures: string[] = []

  function readPage(path: string) {
    const file = join(outDir, path)
    if (!existsSync(file)) return undefined
    if (!html.has(path)) html.set(path, readFileSync(file, 'utf8'))
    return html.get(path)
  }

  function checkTarget(owner: string, href: string) {
    const url = new URL(href, 'https://tutorial.invalid')
    if (!href.startsWith('/') || url.hostname !== 'tutorial.invalid') return

    const path = decodeURIComponent(url.pathname)
    const target = (path.endsWith('/') ? path + 'index.html' : path).slice(1)
    if (!existsSync(join(outDir, target))) {
      failures.push(`${owner}: missing page for ${href}`)
    } else if (url.hash && !readPage(target)?.includes(`id="${decodeURIComponent(url.hash.slice(1))}"`)) {
      failures.push(`${owner}: missing anchor for ${href}`)
    }
  }

  const deployedHref = (href: string) => base + href.slice(1)
  const hasLink = (page: string | undefined, href: string) => page?.includes(`href="${deployedHref(href).replaceAll('&', '&amp;')}"`)

  for (const folder of new Set(topicTaskPages.map(task => task.folder))) {
    const numbers = getTopicTasks(folder).map(task => task.number)
    if (numbers.join(',') !== '0,1,2,3,4,5,6') {
      failures.push(`${folder}: expected Task 0–6, found ${numbers.join(', ')}`)
    }
  }

  for (const task of topicTaskPages) {
    const href = topicTaskHref(task.folder, task.number)
    const owner = href.slice(1)
    const guide = `topic_discussion/${task.folder}/intro.html`
    const home = `learn/${topicSlug(task.folder)}.html`
    const taskPage = readPage(owner)
    if (!taskPage) {
      failures.push(`${owner}: task page was not generated`)
      continue
    }

    const guideTable = readPage(guide)?.match(/<table\b[^>]*>[\s\S]*?<\/table>/)?.[0]
    if (!hasLink(guideTable, href)) failures.push(`${guide}: missing task link in the route table ${href}`)
    const homeContent = readPage(home)?.match(/<main\b[^>]*\bclass="learning-page"[^>]*>[\s\S]*?<\/main>/)?.[0]
    if (!hasLink(homeContent, href)) failures.push(`${home}: missing visible Task ${task.number} link ${href}`)
    if (!hasLink(taskPage, href)) failures.push(`${owner}: missing sidebar link to this task`)

    const next = getNextTopicTask(task)
    const links = [
      ...task.reading,
      ...(task.practice ?? []),
      ...(task.choices ?? []),
      ...(task.optional ?? []),
      ...(next ? [next] : []),
    ]
    for (const link of links) {
      checkTarget(owner, link.href)
      const { href: landingHref } = withTaskReturn(task, link)
      if (landingHref.startsWith('/') && !hasLink(taskPage, landingHref)) {
        failures.push(`${owner}: missing rendered link ${landingHref}`)
      }
    }
  }

  if (failures.length) throw new Error(`Invalid topic task links:\n${failures.join('\n')}`)
}
