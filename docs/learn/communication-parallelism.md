---
layout: page
sidebar: false
title: 通信与并行
description: 理解模型、状态和请求怎么分到多个设备，并判断通信和等待的代价。
footer: false
---

<script setup>
import LearningLanding from '../.vitepress/theme/LearningLanding.vue'
import { topicTaskEntry } from '../.vitepress/topic-task-data'

const folder = 'communication_parallelism'

const page = {
  "parent": { "title": "专题总览", "href": "/learn/topics.html" },
  "section": "横向工程专题",
  "title": "通信与并行",
  "description": "理解模型、状态和请求怎么分到多个设备，并判断通信和等待的代价。",
  "start": topicTaskEntry(folder, 0),
  "intro": "/topic_discussion/communication_parallelism/intro.html",
  "next": [1, 3, 5, 6].map(number => topicTaskEntry(folder, number)),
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
    "caption": "从切分对象和通信原语进入对应并行方式，再检查扩展效果。"
  }
}
</script>

<LearningLanding :page="page" />
