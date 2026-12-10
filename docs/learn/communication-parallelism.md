---
layout: page
sidebar: false
title: 通信与并行
description: 理解模型、状态和请求怎么分到多个设备，并判断通信和等待的代价。
footer: false
---

<script setup>
import LearningLanding from '../.vitepress/theme/LearningLanding.vue'
import { topicTaskEntry, topicTaskSections } from '../.vitepress/topic-task-data'

const folder = 'communication_parallelism'

const page = {
  "parent": { "title": "专题总览", "href": "/learn/topics.html" },
  "section": "横向工程专题",
  "title": "通信与并行",
  "description": "理解模型、状态和请求怎么分到多个设备，并判断通信和等待的代价。",
  "start": topicTaskEntry(folder, 0),
  "intro": "/topic_discussion/communication_parallelism/intro.html",
  "sections": topicTaskSections(folder),
  "resources": [
    {
      "title": "实验环境与预检",
      "href": "/topic_discussion/communication_parallelism/quickstart.html"
    },
    {
      "title": "实验资产表",
      "href": "/topic_discussion/communication_parallelism/experiment_assets.html"
    }
  ],
  "map": {
    "src": "/topic_discussion/communication_parallelism/communication_parallel_roadmap.svg",
    "alt": "通信与并行学习地图",
    "caption": "图中比较训练状态、模型内部计算和请求的切分方式，以及它们如何影响通信和多卡效率。"
  }
}
</script>

<LearningLanding :page="page" />
