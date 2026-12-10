import { readFileSync, writeFileSync } from 'node:fs'

const readme = new URL('../../README.md', import.meta.url)
const overview = new URL('../../docs/project-overview.md', import.meta.url)

// Keep the link rewrites in sync with the Python documentation entry point.
const text = readFileSync(readme, 'utf8')
  .replace(/\r\n?/g, '\n')
  .replace(/^[ \t]*<!-- readme-only -->[^\n]*\n/gm, '')
  .replaceAll('](./docs/', '](./')
  .replace(/(<a\s+href=["']\.\/[^"'#?]+)\.md(?=[#?"'])/g, '$1.html')
  .replaceAll(
    '](./project_test_scripts.md)',
    '](./maintenance.md#%E6%B5%8B%E8%AF%95%E8%84%9A%E6%9C%AC%E7%B4%A2%E5%BC%95)',
  )

writeFileSync(overview, text, 'utf8')
console.log('Synced docs/project-overview.md from README.md')
