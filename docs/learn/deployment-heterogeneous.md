---
layout: page
sidebar: false
title: 模型部署与异构执行
description: 这条路线说明模型文件如何在不同设备和后端上运行，以及如何复测服务和回退版本。
footer: false
---

<script setup>
import LearningLanding from '../.vitepress/theme/LearningLanding.vue'
import { topicTaskEntry, topicTaskSections } from '../.vitepress/topic-task-data'

const folder = 'deployment_heterogeneous'

const page = {
  "parent": { "title": "专题总览", "href": "/learn/topics.html" },
  "section": "横向工程专题",
  "title": "模型部署与异构执行",
  "description": "这条路线说明模型文件如何在不同设备和后端上运行，以及如何复测服务和回退版本。",
  "start": topicTaskEntry(folder, 0),
  "intro": "/topic_discussion/deployment_heterogeneous/intro.html",
  "sections": topicTaskSections(folder),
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
    "caption": "图中列出模型兼容性、单机和多设备运行、上线检查与版本回退。"
  }
}
</script>

<LearningLanding :page="page" />
