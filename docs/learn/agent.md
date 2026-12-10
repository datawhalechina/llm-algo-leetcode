---
layout: page
sidebar: false
title: Agent 基础设施
description: 一次智能体任务可能需要多次模型调用和工具执行。本专题说明如何记录每一步、恢复中断的任务，以及比较完成率和运行成本。
footer: false
---

<script setup>
import LearningLanding from '../.vitepress/theme/LearningLanding.vue'
import { topicTaskEntry, topicTaskSections } from '../.vitepress/topic-task-data'

const folder = 'agent'

const page = {
  "parent": { "title": "专题总览", "href": "/learn/topics.html" },
  "section": "领域专题",
  "title": "Agent 基础设施",
  "description": "一次智能体任务可能需要多次模型调用和工具执行。本专题说明如何记录每一步、恢复中断的任务，以及比较完成率和运行成本。",
  "start": topicTaskEntry(folder, 0),
  "intro": "/topic_discussion/agent/intro.html",
  "sections": topicTaskSections(folder),
  "resources": [
    {
      "title": "Agent 问题链",
      "href": "/topic_discussion/agent/walkthrough.html"
    },
    {
      "title": "实验资产表",
      "href": "/topic_discussion/agent/experiment_assets.html"
    }
  ],
  "map": {
    "src": "/topic_discussion/agent/agent_infrastructure_roadmap.svg",
    "alt": "Agent 基础设施学习地图",
    "caption": "图中串起工具调用、执行环境、任务调度和评测。"
  }
}
</script>

<LearningLanding :page="page" />
