---
layout: page
sidebar: false
title: 算子优化
description: 这条路线比较图融合、内核实现和运行时调度怎样影响算子的输出、显存读写和耗时。
footer: false
---

<script setup>
import LearningLanding from '../.vitepress/theme/LearningLanding.vue'
import { topicTaskEntry, topicTaskSections } from '../.vitepress/topic-task-data'

const folder = 'operator_optimization'

const page = {
  "parent": { "title": "专题总览", "href": "/learn/topics.html" },
  "section": "跨 Part 学习路线",
  "title": "算子优化",
  "description": "这条路线比较图融合、内核实现和运行时调度怎样影响算子的输出、显存读写和耗时。",
  "start": topicTaskEntry(folder, 0),
  "intro": "/topic_discussion/operator_optimization/intro.html",
  "sections": topicTaskSections(folder),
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
