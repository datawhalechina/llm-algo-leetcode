---
layout: page
sidebar: false
title: 量化与压缩
description: 判断哪些状态适合低精度表示，并核对误差、质量与实际执行路径。
footer: false
---

<script setup>
import LearningLanding from '../.vitepress/theme/LearningLanding.vue'
import { topicTaskEntry } from '../.vitepress/topic-task-data'

const folder = 'quantization_compression'

const page = {
  "parent": { "title": "专题总览", "href": "/learn/topics.html" },
  "section": "横向工程专题",
  "title": "量化与压缩",
  "description": "判断哪些状态适合低精度表示，并核对误差、质量与实际执行路径。",
  "start": topicTaskEntry(folder, 0),
  "intro": "/topic_discussion/quantization_compression/intro.html",
  "next": [2, 3, 4, 5].map(number => topicTaskEntry(folder, number)),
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
    "caption": "先确认要压哪一块，再按训练或推理目标选择方法。"
  }
}
</script>

<LearningLanding :page="page" />
