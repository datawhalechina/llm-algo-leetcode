---
layout: page
sidebar: false
title: 模型架构演进
description: 从仅解码器基线理解模型组件，再比较注意力、专家与记忆结构。
footer: false
---

<script setup>
import LearningLanding from '../.vitepress/theme/LearningLanding.vue'
import { topicTaskPath } from '../.vitepress/topic-task-data'

const page = {
  "parent": { "title": "专题总览", "href": "/learn/topics.html" },
  "section": "基础支撑专题",
  "title": "模型架构演进",
  "description": "从仅解码器基线理解模型组件，再比较注意力、专家与记忆结构。",
  "start": {
    "title": "Task 0 · 解码器与架构基线",
    "href": topicTaskPath('llm_architecture_evolution', 0) + '.html',
    "description": "按顺序读解码器主干、分词与输入表示、Transformer 块与残差。"
  },
  "intro": "/topic_discussion/llm_architecture_evolution/intro.html",
  "next": [
    {
      "title": "比较注意力结构",
      "href": "/topic_discussion/llm_architecture_evolution/04_attention_evolution.html",
      "description": "核对头映射、历史表示和对应的资源差异。"
    },
    {
      "title": "理解稀疏专家",
      "href": "/topic_discussion/llm_architecture_evolution/09_moe_sparsity_evolution.html",
      "description": "从路由和负载出发，看稀疏计算如何改变执行。"
    },
    {
      "title": "理解递推与混合记忆",
      "href": "/topic_discussion/llm_architecture_evolution/10_linear_attention_ssm_and_hybrid.html",
      "description": "比较显式历史和递推状态的表示方式。"
    }
  ],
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
