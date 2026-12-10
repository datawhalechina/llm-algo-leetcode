---
layout: page
sidebar: false
title: 性能优化
description: 用可复现的负载定位时间、等待和显存瓶颈，并比较改动前后的完整结果。
footer: false
---

<script setup>
import LearningLanding from '../.vitepress/theme/LearningLanding.vue'
import { topicTaskEntry, topicTaskSections } from '../.vitepress/topic-task-data'

const folder = 'performance_optimization'

const page = {
  "parent": { "title": "专题总览", "href": "/learn/topics.html" },
  "section": "跨 Part 学习路线",
  "title": "性能优化",
  "description": "用可复现的负载定位时间、等待和显存瓶颈，并比较改动前后的完整结果。",
  "start": topicTaskEntry(folder, 0),
  "intro": "/topic_discussion/performance_optimization/intro.html",
  "sections": topicTaskSections(folder),
  "resources": [
    {
      "title": "测量与诊断方法",
      "href": "/topic_discussion/performance_optimization/methods/intro.html"
    },
    {
      "title": "测量资产表",
      "href": "/topic_discussion/performance_optimization/measurement_assets.html"
    }
  ],
  "map": {
    "src": "/topic_discussion/performance_optimization/performance_optimization_roadmap.svg",
    "alt": "性能优化学习地图",
    "caption": "训练和推理共用时间和显存的测量方法。图中也列出单项改动和多项改动一起使用时的比较。"
  }
}
</script>

<LearningLanding :page="page" />
