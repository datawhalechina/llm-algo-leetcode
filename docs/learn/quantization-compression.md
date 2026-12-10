---
layout: page
sidebar: false
title: 量化与压缩
description: 这条路线比较权重、激活和 KV Cache 的低精度表示，以及它们对模型质量、显存和运行速度的影响。
footer: false
---

<script setup>
import LearningLanding from '../.vitepress/theme/LearningLanding.vue'
import { topicTaskEntry, topicTaskSections } from '../.vitepress/topic-task-data'

const folder = 'quantization_compression'

const page = {
  "parent": { "title": "专题总览", "href": "/learn/topics.html" },
  "section": "横向工程专题",
  "title": "量化与压缩",
  "description": "这条路线比较权重、激活和 KV Cache 的低精度表示，以及它们对模型质量、显存和运行速度的影响。",
  "start": topicTaskEntry(folder, 0),
  "intro": "/topic_discussion/quantization_compression/intro.html",
  "sections": topicTaskSections(folder),
  "resources": [
    {
      "title": "实验环境与预检",
      "href": "/topic_discussion/quantization_compression/quickstart.html"
    },
    {
      "title": "实验资产表",
      "href": "/topic_discussion/quantization_compression/experiment_assets.html"
    }
  ],
  "map": {
    "src": "/topic_discussion/quantization_compression/quantization_strategy_map.svg",
    "alt": "量化与压缩路线图，从对象与误差出发，分训练与推理两条路线，最后验证效果",
    "caption": "图中按权重、激活和 KV Cache 列出量化方法，以及它们分别怎样影响训练和推理。"
  }
}
</script>

<LearningLanding :page="page" />
