import type { MarkdownRenderer } from 'vitepress'

const flopsChapter = '01_Hardware_Math_and_Systems/02_LLM_Params_and_FLOPs.md'

const chapterOutlines: Record<string, Record<string, string>> = {
  '00_Prerequisites/07_PyTorch_Autograd_and_Backward.md': {
    'Q1': 'Q1 · 计算图与标量梯度',
    'Q1验证': '验证 · 梯度累积',
    'Q2': 'Q2 · 叶子张量与中间梯度',
    'Q2验证': '验证 · 链式法则',
    'Q3': 'Q3 · 非标量输出与 VJP',
    'Q3验证': '验证 · 上游梯度',
    'Q4': 'Q4 · 保存前向张量',
    'Q4验证': '验证 · 保存与读取',
    'Q5': 'Q5 · 自定义反向',
    'Q5验证': '验证 · gradcheck',
    'Q6': 'Q6 · 分支与共享参数',
    'Q6验证': '验证 · 梯度汇合',
  },
  [flopsChapter]: {
    'Q1': 'Q1 · 参数量估算',
    'Q1小验证': '验证 · 手算参数',
    'Q1扩展验证': '验证 · 7B 级模型',
    'Q2': 'Q2 · 前向 FLOPs',
    'Q2小验证': '验证 · 前向 FLOPs',
    'Q2扩展验证': '验证 · Token 数',
    'Q3': 'Q3 · 训练 FLOPs',
    'Q3小验证': '验证 · 训练耗时',
    'Q4': 'Q4 · MFU',
    'Q4小验证': '验证 · 时间占比',
  },
  '02_PyTorch_Algorithms/04_Attention_MHA_GQA.md': {
    'Step 1': '1 · 注意力的输入与输出',
    'Step 2': '2 · MHA、GQA 与 MQA',
    'Step 3': '3 · 训练与推理的状态',
    'Step 4': '4 · 实现头共享与缓存',
  },
}

export function hasChapterOutline(relativePath: string) {
  return Object.hasOwn(chapterOutlines, relativePath)
}

export function configureChapterPresentation(md: MarkdownRenderer) {
  // Run after VitePress creates heading IDs and permalink text.
  md.core.ruler.after('anchor', 'chapter_presentation', state => {
    const path = state.env.relativePath
    const text = (value: string) => Object.assign(new state.Token('text', '', 0), { content: value })
    const span = (className: string) => {
      const token = new state.Token('span_open', 'span', 1)
      token.attrSet('class', className)
      return token
    }

    if (!hasChapterOutline(path)) return
    const labels = chapterOutlines[path]

    state.tokens.forEach((heading, index) => {
      if (heading.type !== 'heading_open') return
      const inline = state.tokens[index + 1]
      if (!inline.children) return

      if (path === flopsChapter && heading.tag === 'h1') {
        const match = /^(\d+\. )([^|]+) \| (.+)$/.exec(inline.children[0]?.content ?? '')
        if (!match) return
        const [, number, english, chinese] = match
        const subtitle = span('chapter-subtitle')
        subtitle.attrSet('lang', 'en')
        inline.children.splice(0, 1, text(number + chinese), subtitle, text(english), new state.Token('span_close', 'span', -1))
        return
      }

      const prefix = /^((?:Q\d+(?:\s*(?:小验证|扩展验证|验证))?|Step \d+))[：:]/.exec(inline.content)
      const label = prefix && labels[prefix[1].replace(/^(Q\d+)\s+/, '$1')]
      if (!label) return

      if (heading.tag === 'h2' && /^Q\d+\s*验证/.test(inline.content)) {
        heading.tag = state.tokens[index + 2].tag = 'h3'
        heading.attrJoin('class', 'chapter-validation-heading')
      }

      // VitePress reads the short label from the heading and skips .ignore-header.
      const outlineLabel = span('visually-hidden')
      outlineLabel.attrSet('aria-hidden', 'true')
      const permalinkIndex = inline.children.findIndex(token => token.attrGet('class') === 'header-anchor')
      const visible = inline.children.slice(0, permalinkIndex === -1 ? undefined : permalinkIndex)
      const permalink = permalinkIndex === -1 ? [] : inline.children.slice(permalinkIndex)
      inline.children = [
        outlineLabel, text(label), new state.Token('span_close', 'span', -1),
        span('ignore-header'), ...visible, new state.Token('span_close', 'span', -1),
        ...permalink,
      ]
    })

    if (path !== flopsChapter) return
    const metadata = state.tokens.find(token =>
      token.type === 'inline' && token.content.includes('**环境：** CPU-first'),
    )
    const fields = metadata?.children
    if (!fields) return

    const fieldIndex = (label: string) => fields.findIndex((token, index) =>
      token.type === 'strong_open' && fields[index + 1]?.content === label,
    )
    const environment = fieldIndex('环境：')
    const tags = fieldIndex('标签：')
    const audience = fieldIndex('目标人群：')
    if (environment < 0 || tags <= environment || audience <= tags ||
      !/^\s*\|\s*$/.test(fields[audience - 1].content)) return

    const callout = state.tokens.findIndex((token, index) =>
      token.type === 'blockquote_open' && state.tokens[index + 2]?.content.includes('云端运行环境'),
    )
    if (callout < 0) return
    const close = state.tokens.findIndex((token, index) => index > callout && token.type === 'blockquote_close')
    if (close < 0) return

    const links = state.tokens.slice(callout, close)
      .flatMap(token => token.children ?? [])
      .filter(token => token.type === 'link_open')
    if (links.length !== 2) return

    fields.splice(audience - 1)

    const paragraph = new state.Token('paragraph_open', 'p', 1)
    paragraph.attrSet('class', 'chapter-run-links')
    const inline = new state.Token('inline', '', 0)
    inline.children = [
      text('运行 Notebook'), links[0], text('Colab'), new state.Token('link_close', 'a', -1),
      links[1], text('魔搭社区'), new state.Token('link_close', 'a', -1),
    ]
    state.tokens.splice(callout, close - callout + 1, paragraph, inline, new state.Token('paragraph_close', 'p', -1))
  })
}
