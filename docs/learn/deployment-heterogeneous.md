---
layout: page
sidebar: false
title: 模型部署与异构执行
description: 把模型产物、目标设备和执行后端接成可复测、可回退的部署方案。
footer: false
---

<script setup>
import LearningLanding from '../.vitepress/theme/LearningLanding.vue'
import { topicTaskEntry } from '../.vitepress/topic-task-data'

const folder = 'deployment_heterogeneous'

const page = {
  "parent": { "title": "专题总览", "href": "/learn/topics.html" },
  "section": "横向工程专题",
  "title": "模型部署与异构执行",
  "description": "把模型产物、目标设备和执行后端接成可复测、可回退的部署方案。",
  "start": topicTaskEntry(folder, 0),
  "intro": "/topic_discussion/deployment_heterogeneous/intro.html",
  "next": [1, 2, 5, 6].map(number => topicTaskEntry(folder, number)),
  "resources": [
    {
      "title": "实验环境与预检",
      "href": "/topic_discussion/deployment_heterogeneous/quickstart.html"
    },
    {
      "title": "实验资产表",
      "href": "/topic_discussion/deployment_heterogeneous/experiment_assets.html"
    }
  ],
  "map": {
    "src": "/topic_discussion/deployment_heterogeneous/deployment_heterogeneous_roadmap.svg",
    "alt": "模型部署与异构执行学习地图",
    "caption": "先核对产物和执行，再评估服务拓扑与交付条件。"
  }
}
</script>

<LearningLanding :page="page" />
