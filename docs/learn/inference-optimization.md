---
layout: page
sidebar: false
title: 推理优化
description: 推理优化专题学习首页，从请求与测量基线进入解码、KV Cache 和服务调度。
footer: false
---

<script setup>
import LearningLanding from '../.vitepress/theme/LearningLanding.vue'
import { topicTaskEntry } from '../.vitepress/topic-task-data'

const folder = 'inference_optimization'

const page = {
  parent: { title: '专题总览', href: '/learn/topics.html' },
  section: '跨 Part 学习路线',
  title: '推理优化',
  description: '从一次请求出发，定位模型计算、缓存和调度中的等待，再在固定负载下验证优化收益。',
  start: topicTaskEntry(folder, 0, '请求从排队到结束的时间线，给出了首词元延迟与生成间隔的测量边界。'),
  intro: '/topic_discussion/inference_optimization/intro.html',
  next: [1, 2, 4, 6].map(number => topicTaskEntry(folder, number)),
  resources: [
    { title: '推理实验环境与预检', href: '/topic_discussion/inference_optimization/quickstart.html' },
    { title: '推理实验资产表', href: '/topic_discussion/inference_optimization/experiment_assets.html' },
  ],
  map: {
    src: '/topic_discussion/inference_optimization/inference_optimization_roadmap.svg',
    alt: '推理优化学习顺序与共同测量基线',
    caption: '请求基线用于比较前向、解码、缓存、调度和低精度执行。各项改动最后都回到同一负载复测。',
  },
}
</script>

<LearningLanding :page="page" />
