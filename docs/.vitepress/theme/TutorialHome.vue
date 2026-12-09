<script setup lang="ts">
import { withBase } from 'vitepress'

const starts = [
  { title: '刚开始用 Python 或 PyTorch', label: '从 Part 00 开始', href: '/00_Prerequisites/intro.html' },
  { title: '会 PyTorch，想跑模型和训练代码', label: '从 Part 02 开始', href: '/02_PyTorch_Algorithms/intro.html' },
  { title: '想理解 GPU、显存或多卡通信', label: '从 Part 01 开始', href: '/01_Hardware_Math_and_Systems/intro.html' },
  { title: '有具体问题，想做完整实验', label: '从 Part 05 选项目', href: '/05_Integrated_Projects_and_Decisions/intro.html' },
]

const parts = [
  { number: '00', title: 'Python、PyTorch 与实验基础', description: '张量、自动求导、训练循环和调试。', href: '/00_Prerequisites/intro.html' },
  { number: '01', title: '硬件、数学与系统', description: '数值精度、GPU、访存、通信和并行。', href: '/01_Hardware_Math_and_Systems/intro.html' },
  { number: '02', title: 'PyTorch 算法实战', description: '用 Notebook 验证模型、训练、推理和量化机制。', href: '/02_PyTorch_Algorithms/intro.html' },
  { number: '03', title: 'Triton 算子开发', description: '编写 GPU 算子，测量访存与计算效率。', href: '/03_Triton_Kernels/intro.html' },
  { number: '04', title: 'CUDA C++ 与系统优化', description: 'CUDA 编程、性能分析和分布式系统优化。', href: '/04_CUDA_and_System_Optimization/intro.html' },
  { number: '05', title: '综合项目与决策', description: '在明确约束下做端到端验证并比较方案。', href: '/05_Integrated_Projects_and_Decisions/intro.html' },
]

const topics = [
  { title: '模型架构与训练', description: '理解 Transformer 的前向计算、反向传播和参数更新。', href: '/topic_discussion/model_architecture_and_training/intro.html' },
  { title: '后训练优化', description: '学习 SFT、LoRA、偏好对齐与评测。', href: '/topic_discussion/post_training_optimization/intro.html' },
  { title: '推理优化', description: '理解解码、KV Cache、批处理和服务调度。', href: '/topic_discussion/inference_optimization/intro.html' },
  { title: '性能优化', description: '建立测量基线，定位延迟、吞吐和显存瓶颈。', href: '/topic_discussion/performance_optimization/intro.html' },
  { title: '算子优化', description: '从算子和访存分析走到 Triton、CUDA 与端到端验证。', href: '/topic_discussion/operator_optimization/intro.html' },
]

const roadmap = withBase('/decorative/tutorial_roadmap_hero_v6.svg')
</script>

<template>
  <main class="tutorial-home">
    <div class="home-shell">
      <section id="从哪开始" class="hero" aria-labelledby="home-title">
        <div class="hero-copy">
          <p class="wordmark" lang="en">hugging-infra</p>
          <h1 id="home-title">模型之下</h1>
          <p class="hero-subtitle">大模型训练、推理与优化原理</p>
          <p class="hero-description">模型表现背后，训练怎么发生、推理如何运行、性能为什么受限、显存如何优化。</p>
          <nav class="hero-actions" aria-label="学习入口">
            <a class="hero-action hero-action-primary" href="#按-part-学习">
              <span>按 Part 学习</span>
              <small lang="en">Learn by Part</small>
            </a>
            <a class="hero-action" href="#按方向学习">
              <span>按方向学习</span>
              <small lang="en">Learn by Topic</small>
            </a>
          </nav>
        </div>

        <div class="start-panel">
          <h2>从哪开始</h2>
          <ul>
            <li v-for="entry in starts" :key="entry.href">
              <a :href="withBase(entry.href)">
                <span class="start-question">{{ entry.title }}</span>
                <span class="start-answer">{{ entry.label }} <span aria-hidden="true">→</span></span>
              </a>
            </li>
          </ul>
        </div>
      </section>

      <section id="按-part-学习" class="home-section" aria-labelledby="part-title">
        <div class="section-heading">
          <h2 id="part-title">按 Part 学习</h2>
          <p>六个 Part 从基础、机制实现走到系统优化和项目验证。</p>
        </div>
        <ol class="part-grid">
          <li v-for="part in parts" :key="part.number">
            <a class="part-card" :href="withBase(part.href)">
              <span class="part-number">Part {{ part.number }}</span>
              <span class="part-info">
                <span class="entry-title">{{ part.title }}</span>
                <span class="entry-description">{{ part.description }}</span>
              </span>
              <span class="entry-arrow" aria-hidden="true">→</span>
            </a>
          </li>
        </ol>
      </section>

      <section id="按方向学习" class="home-section" aria-labelledby="topic-title">
        <div class="section-heading">
          <h2 id="topic-title">按方向学习</h2>
          <p>每条导读把相关 Part 的小节、Notebook 和项目串成一条学习路线。</p>
        </div>
        <ul class="topic-list">
          <li v-for="topic in topics" :key="topic.href">
            <a class="topic-link" :href="withBase(topic.href)">
              <span class="entry-title">{{ topic.title }}</span>
              <span class="entry-description">{{ topic.description }}</span>
              <span class="entry-arrow" aria-hidden="true">→</span>
            </a>
          </li>
        </ul>
        <a class="text-link" :href="withBase('/topic_discussion/intro.html')">查看完整专题总览 <span aria-hidden="true">→</span></a>
      </section>

      <section class="home-section map-section" aria-labelledby="map-title">
        <div class="section-heading">
          <h2 id="map-title">课程路线图</h2>
          <a class="text-link" :href="roadmap">查看大图 <span aria-hidden="true">↗</span></a>
        </div>
        <a class="map-image" :href="roadmap" aria-label="查看课程路线图原图">
          <img :src="roadmap" alt="Part 00–05、五条跨 Part 路线和三条工程生命线" width="1600" height="880" loading="lazy" decoding="async">
        </a>
      </section>

      <nav class="home-footer" aria-label="项目与运行资料">
        <a :href="withBase('/guide.html')">使用指南与实验环境</a>
        <a :href="withBase('/project-overview.html')">项目概览与许可</a>
        <a :href="withBase('/project-overview.html#english-version')" lang="en">English overview</a>
      </nav>
    </div>
  </main>
</template>

<style scoped>
.tutorial-home {
  --home-accent: #0e675d;
  --home-accent-soft: #e7f2ec;
  --home-border: #dce5df;
  --home-surface: #fffef9;
  --home-ink: #172a29;
  --home-muted: #4f625d;
  min-height: 100vh;
  color: var(--home-ink);
  background: #f3f5ef;
  font-family: "Inter", "Noto Sans CJK SC", "PingFang SC", "Microsoft YaHei", sans-serif;
}
:global(.dark .tutorial-home) {
  --home-accent: #8cddc7;
  --home-accent-soft: #203d36;
  --home-border: #334742;
  --home-surface: #192724;
  --home-ink: #f0f5f0;
  --home-muted: #b7c5be;
  background: #121b18;
}
.home-shell { max-width: 1196px; margin: 0 auto; padding: clamp(22px, 4vw, 52px) clamp(16px, 4vw, 42px) 24px; }
.hero {
  display: grid;
  grid-template-columns: minmax(0, 1.15fr) minmax(0, .85fr);
  gap: clamp(20px, 4vw, 54px);
  align-items: center;
  padding: clamp(22px, 5vw, 60px);
  color: #f4f9ee;
  background: radial-gradient(ellipse at 92% 4%, #215348, transparent 64%), #102824;
  border: 1px solid #2c4c43;
  border-radius: 26px;
  scroll-margin-top: calc(var(--vp-nav-height) + 20px);
}
.hero-copy { min-width: 0; }
.wordmark {
  margin: 0 0 15px;
  font: 600 14px/1.3 "IBM Plex Mono", "DejaVu Sans Mono", monospace;
  letter-spacing: .045em;
  color: #9ddbc8;
}
.hero h1 {
  margin: 0;
  font: 750 clamp(48px, 7vw, 98px)/1.08 "Noto Serif CJK SC", "Songti SC", "SimSun", serif;
  letter-spacing: -.06em;
}
.hero-subtitle { margin: 16px 0 0; font-size: clamp(18px, 2.35vw, 28px); line-height: 1.4; font-weight: 700; }
.hero-description { max-width: 29em; margin: 12px 0 0; color: #c2d8ce; font-size: 15px; line-height: 1.85; }
.hero-actions { display: flex; flex-wrap: wrap; gap: 10px; margin-top: 26px; }
.hero-action {
  display: flex; flex-direction: column; gap: 1px; flex: 0 1 auto;
  min-width: 128px; min-height: 54px; padding: 9px 14px;
  border: 1px solid #728e83; border-radius: 10px; color: #f4f9ee;
  font-size: 15px; line-height: 1.45; font-weight: 700;
}
.hero-action small { font-size: 11px; font-weight: 450; }
.hero-action-primary { color: #17352b; background: #b8e6cb; border-color: #b8e6cb; }
.hero-action:hover { background: #294d44; }
.hero-action-primary:hover { background: #d2f1dc; }
.start-panel { padding: 17px 19px 7px; border: 1px solid #547166; border-radius: 15px; background: #173a32; }
.start-panel h2 { margin: 0 0 6px; color: #ecf6ee; font-size: 19px; line-height: 1.35; font-weight: 750; }
.start-panel ul, .part-grid, .topic-list { padding: 0; margin: 0; list-style: none; }
.start-panel li + li { border-top: 1px solid #456458; }
.start-panel a { display: flex; justify-content: space-between; align-items: center; gap: 9px; min-height: 43px; padding: 8px 0; font-size: 13px; line-height: 1.45; }
.start-question { color: #e1eee5; }
.start-answer { flex: none; color: #b8e6cb; font-weight: 650; }
.start-panel a:hover .start-answer { text-decoration: underline; text-underline-offset: 4px; }
.home-section { margin-top: clamp(34px, 6vw, 76px); scroll-margin-top: calc(var(--vp-nav-height) + 20px); }
.section-heading { display: flex; justify-content: space-between; align-items: baseline; flex-wrap: wrap; gap: 6px 16px; margin-bottom: 16px; }
.section-heading h2 { margin: 0; font: 750 clamp(23px, 3.2vw, 36px)/1.24 "Noto Serif CJK SC", "Songti SC", serif; }
.section-heading p { margin: 0; color: var(--home-muted); font-size: 14px; line-height: 1.65; }
.part-grid { display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 10px; }
.part-card {
  display: flex; align-items: center; gap: 13px; height: 100%; min-height: 86px;
  padding: 13px 15px; background: var(--home-surface); border: 1px solid var(--home-border);
  border-radius: 12px;
}
.part-number {
  flex: none; padding: 6px 7px; border-radius: 6px; background: var(--home-accent-soft); color: var(--home-accent);
  font: 650 12px/1.35 "IBM Plex Mono", "DejaVu Sans Mono", monospace;
}
.part-info { display: grid; gap: 3px; }
.entry-title { color: var(--home-ink); font-size: 15px; font-weight: 750; line-height: 1.45; }
.entry-description { color: var(--home-muted); font-size: 13px; line-height: 1.65; }
.entry-arrow { margin-left: auto; color: var(--home-accent); font-size: 18px; line-height: 1; }
.part-card:hover, .topic-link:hover { background: var(--home-accent-soft); }
.topic-list { overflow: hidden; background: var(--home-surface); border: 1px solid var(--home-border); border-radius: 15px; }
.topic-list li + li { border-top: 1px solid var(--home-border); }
.topic-link { display: grid; grid-template-columns: 10em minmax(0, 1fr) 1.2em; align-items: center; gap: 12px; min-height: 55px; padding: 12px 16px; }
.text-link { display: inline-flex; gap: 7px; align-items: center; color: var(--home-accent); font-size: 14px; font-weight: 700; }
.text-link:hover, .home-footer a:hover { text-decoration: underline; text-underline-offset: 4px; }
.topic-list + .text-link { margin-top: 13px; }
.map-image { display: block; }
.map-image img { display: block; width: 100%; height: auto; border-radius: 16px; }
.home-footer { display: flex; flex-wrap: wrap; gap: 10px 26px; margin-top: 24px; padding: 20px 0; border-top: 1px solid var(--home-border); color: var(--home-muted); font-size: 14px; }
.tutorial-home a:focus-visible { outline: 2px solid var(--home-accent); outline-offset: 3px; }
.hero a:focus-visible { outline-color: #b8e6cb; }

@media (max-width: 820px) {
  .hero { grid-template-columns: 1fr; align-items: start; }
  .start-panel { padding: 14px 15px 5px; }
}
@media (max-width: 600px) {
  .hero { border-radius: 18px; }
  .hero-description { font-size: 14px; }
  .hero-actions { margin-top: 20px; }
  .hero-action { min-width: 120px; flex: 1 0 auto; }
  .part-grid { grid-template-columns: 1fr; }
  .part-card { min-height: 68px; }
  .topic-link { grid-template-columns: 1fr auto; gap: 2px 10px; }
  .topic-link .entry-description { grid-row: 2; }
  .topic-link .entry-arrow { grid-area: 1 / 2 / span 2 / 3; }
}
@media (max-width: 370px) {
  .start-panel a { align-items: flex-start; flex-direction: column; gap: 3px; }
}
</style>
