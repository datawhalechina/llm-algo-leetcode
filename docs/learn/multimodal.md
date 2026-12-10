---
layout: page
sidebar: false
title: 多模态与视觉推理
description: 从图像表示分别进入目标检测和视觉语言推理，并核对任务质量与执行成本。
footer: false
---

<script setup>
import LearningLanding from '../.vitepress/theme/LearningLanding.vue'
import { topicTaskEntry } from '../.vitepress/topic-task-data'

const folder = 'multimodal'

const page = {
  "parent": { "title": "专题总览", "href": "/learn/topics.html" },
  "section": "领域专题",
  "title": "多模态与视觉推理",
  "description": "从图像表示分别进入目标检测和视觉语言推理，并核对任务质量与执行成本。",
  "start": topicTaskEntry(folder, 0),
  "intro": "/topic_discussion/multimodal/intro.html",
  "next": [1, 3, 5, 6].map(number => topicTaskEntry(folder, number)),
  "resources": [
    {
      "title": "多模态问题链",
      "href": "/topic_discussion/multimodal/walkthrough.html"
    },
    {
      "title": "实验资产表",
      "href": "/topic_discussion/multimodal/experiment_assets.html"
    }
  ],
  "map": {
    "src": "/topic_discussion/multimodal/multimodal_overview.svg",
    "alt": "多模态与视觉推理学习地图",
    "caption": "两条路线共享视觉编码基础，分别验证检测和图文生成质量。"
  }
}
</script>

<LearningLanding :page="page" />
