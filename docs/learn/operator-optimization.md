---
layout: page
sidebar: false
title: 算子优化
description: 从算子的数值语义和运行轨迹出发，选择图融合、内核实现或运行时改动。
footer: false
---

<script setup>
import LearningLanding from '../.vitepress/theme/LearningLanding.vue'
import { topicTaskEntry } from '../.vitepress/topic-task-data'

const folder = 'operator_optimization'

const page = {
  "parent": { "title": "专题总览", "href": "/learn/topics.html" },
  "section": "跨 Part 学习路线",
  "title": "算子优化",
  "description": "从算子的数值语义和运行轨迹出发，选择图融合、内核实现或运行时改动。",
  "start": topicTaskEntry(folder, 0),
  "intro": "/topic_discussion/operator_optimization/intro.html",
  "nextTitle": "按瓶颈选择入口",
  "next": [1, 2, 4, 5, 6].map(number => topicTaskEntry(folder, number)),
  "resources": [
    {
      "title": "实验环境与预检",
      "href": "/topic_discussion/operator_optimization/quickstart.html"
    },
    {
      "title": "实验资产表",
      "href": "/topic_discussion/operator_optimization/experiment_assets.html"
    },
    {
      "title": "完整 Task 0–6 路线图",
      "href": "/topic_discussion/operator_optimization/operator_optimization_task_route.svg"
    }
  ]
}
</script>

<LearningLanding :page="page" />
