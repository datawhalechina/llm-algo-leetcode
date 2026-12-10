<script setup lang="ts">
import { withBase } from 'vitepress'
import { computed } from 'vue'

interface Entry {
  title: string
  href: string
  description?: string
}

interface LandingSection {
  title: string
  entries: readonly Entry[]
  intro?: Entry
}

interface LearningPage {
  section: string
  title: string
  description: string
  start?: Entry
  startLabel?: string
  startInHero?: boolean
  relatedReading?: readonly Entry[]
  intro: string
  introLabel?: string
  next?: Entry[]
  nextTitle?: string
  sections?: LandingSection[]
  resources: Entry[]
  resourceLabel?: string
  completion?: string
  map?: { src: string; alt: string; caption: string }
}

const props = defineProps<{ page: LearningPage }>()

const sections = computed<LandingSection[]>(() => {
  const { page } = props
  const following = page.sections ?? [{ title: page.nextTitle ?? '接下来学什么', entries: page.next ?? [] }]
  if (!page.start || page.startInHero) return following

  return [{
    title: page.startLabel ?? '第一步',
    entries: [page.start, ...(page.relatedReading ?? [])],
    intro: { title: page.introLabel ?? '查看完整导读', href: page.intro },
  }, ...following]
})
</script>

<template>
  <main class="learning-page" :class="{ 'task-landing': page.completion }">
    <header class="learning-hero" :class="{ 'directory-hero': !page.start || !page.startInHero }">
      <div class="learning-heading">
        <p class="learning-section">{{ page.section }}</p>
        <h1>{{ page.title }}</h1>
        <p class="learning-description">{{ page.description }}</p>
        <a v-if="!page.start" class="intro-link" :href="withBase(page.intro)">
          {{ page.introLabel ?? '查看完整导读' }} <span aria-hidden="true">↗</span>
        </a>
      </div>
      <div v-if="page.start && page.startInHero" class="first-step">
        <h2>{{ page.startLabel ?? '第一步' }}</h2>
        <a class="start-entry" :href="withBase(page.start.href)">
          {{ page.start.title }} <span aria-hidden="true">→</span>
        </a>
        <p>{{ page.start.description }}</p>
        <a class="intro-link" :href="withBase(page.intro)">
          {{ page.introLabel ?? '查看完整导读' }} <span aria-hidden="true">↗</span>
        </a>
      </div>
    </header>

    <section
      v-for="(section, index) in sections"
      :key="section.title"
      class="landing-section"
      :class="{ 'first-step-section': section.intro }"
      :aria-labelledby="'entries-title-' + index"
    >
      <div class="section-heading">
        <h2 :id="'entries-title-' + index">{{ section.title }}</h2>
        <a v-if="section.intro" class="text-link" :href="withBase(section.intro.href)">
          {{ section.intro.title }} <span aria-hidden="true">↗</span>
        </a>
      </div>
      <ul class="learning-entries">
        <li v-for="(entry, entryIndex) in section.entries" :key="entry.href">
          <a
            :href="withBase(entry.href)"
            :class="{ 'entry-with-description': entry.description, 'start-entry': section.intro && entryIndex === 0 }"
          >
            <span class="entry-name">{{ entry.title }}</span>
            <span v-if="entry.description" class="entry-explanation">{{ entry.description }}</span>
            <span class="entry-arrow" aria-hidden="true">→</span>
          </a>
        </li>
      </ul>
    </section>

    <section v-if="page.map" class="landing-section" aria-labelledby="learning-map-title">
      <div class="section-heading">
        <h2 id="learning-map-title">学习地图</h2>
        <a class="text-link" :href="withBase(page.map.src)">查看大图 <span aria-hidden="true">↗</span></a>
      </div>
      <figure>
        <a :href="withBase(page.map.src)" :aria-label="'查看原图：' + page.map.alt">
          <img :src="withBase(page.map.src)" :alt="page.map.alt" loading="lazy" decoding="async">
        </a>
        <figcaption>{{ page.map.caption }}</figcaption>
      </figure>
    </section>

    <section v-if="page.completion" class="landing-section" aria-labelledby="task-completion-title">
      <h2 id="task-completion-title">完成标准</h2>
      <p>{{ page.completion }}</p>
    </section>

    <nav v-if="page.resources.length" class="learning-resources" :aria-label="page.resourceLabel ?? '运行与参考资料'">
      <a v-for="entry in page.resources" :key="entry.href" :href="withBase(entry.href)">{{ entry.title }}</a>
    </nav>
  </main>
</template>

<style scoped>
.learning-page {
  --landing-accent: #0e675d;
  --landing-border: #dce5df;
  --landing-surface: #fffef9;
  --landing-hover: #e7f2ec;
  --landing-ink: #172a29;
  --landing-muted: #4f625d;
  width: min(100% - 32px, 1040px);
  margin: 0 auto;
  padding: clamp(20px, 4vw, 42px) 0;
  color: var(--landing-ink);
}
:global(.dark .learning-page) {
  --landing-accent: #8cddc7;
  --landing-border: #334742;
  --landing-surface: #192724;
  --landing-hover: #203d36;
  --landing-ink: #f0f5f0;
  --landing-muted: #b7c5be;
}
.learning-resources { display: flex; flex-wrap: wrap; gap: 8px 16px; }
.learning-resources a, .text-link { color: var(--landing-accent); font-weight: 650; }
.learning-resources a:hover, .text-link:hover, .intro-link:hover { text-decoration: underline; text-underline-offset: 4px; }
.learning-hero {
  display: grid; grid-template-columns: minmax(0, 1.25fr) minmax(0, .85fr);
  align-items: center; gap: clamp(20px, 5vw, 52px);
  padding: clamp(24px, 5vw, 51px); color: #f4f9ee;
  background: radial-gradient(ellipse at 94% 0%, #225448, transparent 64%), #102824;
  border: 1px solid #2c4c43; border-radius: 22px;
}
.learning-section { margin: 0 0 9px; color: #9ddbc8; font: 650 14px/1.45 "DejaVu Sans Mono", "Noto Sans CJK SC", monospace; }
.learning-heading { container-type: inline-size; }
.directory-hero { grid-template-columns: 1fr; }
.directory-hero .intro-link { display: inline-block; margin-top: 12px; }
.learning-hero h1 {
  margin: 0;
  font: 750 clamp(24px, 10cqi, 58px)/1.16 "Noto Serif CJK SC", "Songti SC", serif;
  text-wrap: balance;
}
.learning-description { max-width: 34em; margin: 12px 0 0; color: #c2d8ce; font-size: 15px; line-height: 1.72; }
.first-step { padding: 15px 18px; border: 1px solid #547166; border-radius: 13px; background: #173a32; }
.first-step h2 { margin: 0 0 8px; color: #c2d8ce; font-size: 14px; font-weight: 650; }
.first-step .start-entry { display: inline-block; color: #e4fae8; font-size: 17px; line-height: 1.45; font-weight: 750; }
.first-step .start-entry:hover { color: #b8e6cb; }
.first-step p { margin: 8px 0; color: #e1eee5; font-size: 13px; line-height: 1.65; }
.intro-link { color: #b8e6cb; font-size: 13px; font-weight: 650; }
.landing-section { margin-top: clamp(27px, 5vw, 52px); }
.landing-section h2 { margin: 0 0 12px; font: 750 clamp(22px, 3.5vw, 31px)/1.3 "Noto Serif CJK SC", "Songti SC", serif; }
.learning-entries { margin: 0; padding: 0; list-style: none; border: 1px solid var(--landing-border); border-radius: 12px; background: var(--landing-surface); }
.learning-entries li + li { border-top: 1px solid var(--landing-border); }
.learning-entries a { display: grid; grid-template-columns: minmax(0, 1fr) auto; align-items: baseline; gap: 12px; min-height: 52px; padding: 12px 14px; }
.learning-entries .entry-with-description { grid-template-columns: minmax(12em, .75fr) minmax(0, 1.25fr) auto; }
.learning-entries a:hover { background: var(--landing-hover); }
.entry-name { font-size: 15px; font-weight: 750; }
.entry-explanation, figcaption { color: var(--landing-muted); font-size: 13px; line-height: 1.65; }
.entry-arrow { color: var(--landing-accent); font-weight: 750; }
.section-heading { display: flex; flex-wrap: wrap; justify-content: space-between; align-items: baseline; gap: 0 10px; }
.first-step-section { margin-top: clamp(20px, 3vw, 32px); }
.first-step-section + .landing-section { margin-top: clamp(24px, 4vw, 40px); }
.first-step-section .learning-entries { border-inline-start: 3px solid var(--landing-accent); }
.first-step-section .start-entry .entry-name { color: var(--landing-accent); font-size: 16px; }
.text-link { font-size: 13px; }
figure { margin: 0; }
figure img { display: block; width: 100%; height: auto; border-radius: 12px; }
figcaption { margin-top: 8px; }
.learning-resources { margin-top: 24px; padding: 16px 0; border-top: 1px solid var(--landing-border); font-size: 14px; }
.learning-page a:focus-visible { outline: 2px solid var(--landing-accent); outline-offset: 3px; }
.first-step a:focus-visible { outline-color: #b8e6cb; }

.task-landing .learning-hero {
  gap: clamp(18px, 4vw, 38px);
  padding: clamp(22px, 3.5vw, 36px);
}
.task-landing .learning-hero h1 { font-size: clamp(25px, 3.4vw, 40px); }
.task-landing .landing-section { margin-top: clamp(24px, 3.5vw, 36px); }
.task-landing .landing-section h2 { font-size: clamp(21px, 2.5vw, 25px); }
@media (max-width: 700px) {
  .learning-hero { grid-template-columns: 1fr; border-radius: 16px; }
  .learning-entries .entry-with-description { grid-template-columns: 1fr auto; gap: 3px 8px; }
  .entry-explanation { grid-row: 2; }
  .entry-with-description .entry-arrow { grid-area: 1 / 2 / span 2 / 3; }
}
</style>
