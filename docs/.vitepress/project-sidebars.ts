import type { DefaultTheme } from 'vitepress/theme'

const partPath = '/05_Integrated_Projects_and_Decisions/'
const overview = { text: 'Part 05 项目总览', link: partPath + 'intro' }

interface Project {
  title: string
  folder: string
  entry: string
  pages: readonly [title: string, file: string][]
  legacyPage?: string
}

const projects: Project[] = [
  {
    title: '推理服务交付',
    folder: '01_Inference_Service',
    entry: 'index',
    pages: [['项目 Notebook', 'Inference_Service_Project']],
    legacyPage: '01_Inference_Service_Integrated_Project',
  },
  {
    title: '后训练交付',
    folder: '02_Post_Training_Delivery',
    entry: 'index',
    pages: [
      ['项目 Notebook', 'Post_Training_Delivery_Project'],
      ['小模型 Agentic RL 扩展', partPath + '02_Post_Training_Delivery_Project'],
    ],
    legacyPage: '02_Post_Training_Delivery_Project',
  },
  {
    title: '端到端性能优化与回归',
    folder: '03_Performance_Optimization_Delivery',
    entry: 'index',
    pages: [['项目 Notebook', 'Performance_Optimization_Delivery_Project']],
  },
  {
    title: '量化交付',
    folder: '04_Quantization_Delivery',
    entry: 'index',
    pages: [['项目 Notebook', 'Quantization_Delivery_Project']],
  },
  {
    title: '算子优化交付',
    folder: '05_Operator_Optimization_Delivery',
    entry: 'index',
    pages: [['项目 Notebook', 'Operator_Optimization_Delivery_Project']],
  },
  {
    title: '推测解码原理与实验',
    folder: '06_Speculative_Decoding_Delivery',
    entry: 'index',
    pages: [
      ['安装与启动', 'README'],
      ['实验环境', 'ENVIRONMENT'],
      ['01 · 推测解码原理', '01_Speculative_Decoding_Theory'],
      ['02 · CPU 模拟', '02_CPU_Simulation'],
      ['03 · Qwen + EAGLE-3', '03_Qwen_EAGLE3'],
      ['04 · Gemma 推测解码', '04_Gemma_Speculative_Decoding'],
    ],
  },
  {
    title: '开放实践项目模板',
    folder: 'open_practice/_template',
    entry: 'README',
    pages: [['项目说明页模板', 'index']],
  },
]

export const projectSidebars: DefaultTheme.SidebarMulti = {
  [partPath]: [{
    text: 'Part 05 · 综合项目与决策收口',
    items: [
      overview,
      ...projects.map(project => ({
        text: project.title,
        link: `${partPath}${project.folder}/${project.entry}`,
      })),
    ],
  }],
}

for (const project of projects) {
  const base = `${partPath}${project.folder}/`
  const sidebar = [{
    text: project.title,
    items: [
      { text: '返回 Part 05 项目总览', link: overview.link },
      { text: project.entry === 'README' ? '项目文件夹模板' : '项目说明与运行入口', link: base + project.entry },
      ...project.pages.map(([text, page]) => ({
        text,
        link: page.startsWith('/') ? page : base + page,
      })),
    ],
  }]
  projectSidebars[base] = sidebar
  if (project.legacyPage) projectSidebars[`${partPath}${project.legacyPage}.md`] = sidebar
}
