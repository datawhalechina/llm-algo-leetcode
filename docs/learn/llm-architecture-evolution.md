---
layout: page
sidebar: false
title: 模型架构演进
description: 这条路线以解码器为例，比较不同模型的注意力、稀疏专家和历史状态。
footer: false
---

<script setup>
import LearningLanding from '../.vitepress/theme/LearningLanding.vue'
import { topicTaskEntry, topicTaskSections } from '../.vitepress/topic-task-data'

const folder = 'llm_architecture_evolution'

const page = {
  "parent": { "title": "专题总览", "href": "/learn/topics.html" },
  "section": "基础支撑专题",
  "title": "模型架构演进",
  "description": "这条路线以解码器为例，比较不同模型的注意力、稀疏专家和历史状态。",
  "start": topicTaskEntry(folder, 0),
  "intro": "/topic_discussion/llm_architecture_evolution/intro.html",
  "sections": topicTaskSections(folder),
  "resources": [
    {
      "title": "架构演进问题链",
      "href": "/topic_discussion/llm_architecture_evolution/walkthrough.html"
    },
    {
      "title": "实验资产表",
      "href": "/topic_discussion/llm_architecture_evolution/experiment_assets.html"
    }
  ],
  "map": {
    "src": "/topic_discussion/llm_architecture_evolution/llm_architecture_evolution_roadmap.svg",
    "alt": "模型架构演进路线图，从解码器主干出发，按组件深入，最后核对模型结构",
    "caption": "学习地图从同一个解码器展开，标出注意力、位置编码、前馈网络和历史状态各自改变的计算。"
  }
}
</script>

<LearningLanding :page="page" />
