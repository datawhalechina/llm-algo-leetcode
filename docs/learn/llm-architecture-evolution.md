---
layout: page
sidebar: false
title: 模型架构演进
description: 从仅解码器基线理解模型组件，再比较注意力、专家与记忆结构。
footer: false
---

<script setup>
import LearningLanding from '../.vitepress/theme/LearningLanding.vue'
import { topicTaskEntry } from '../.vitepress/topic-task-data'

const folder = 'llm_architecture_evolution'

const page = {
  "parent": { "title": "专题总览", "href": "/learn/topics.html" },
  "section": "基础支撑专题",
  "title": "模型架构演进",
  "description": "从仅解码器基线理解模型组件，再比较注意力、专家与记忆结构。",
  "start": topicTaskEntry(folder, 0),
  "intro": "/topic_discussion/llm_architecture_evolution/intro.html",
  "next": [1, 3, 4, 5].map(number => topicTaskEntry(folder, number)),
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
    "caption": "先走一遍解码器的数据流，再按想弄清的组件选路线。"
  }
}
</script>

<LearningLanding :page="page" />
