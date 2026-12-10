---
layout: page
sidebar: false
title: Agent 基础设施
description: 追踪模型调用、工具执行和上下文如何组成一个可观察、可评测的多步任务。
footer: false
---

<script setup>
import LearningLanding from '../.vitepress/theme/LearningLanding.vue'
import { topicTaskEntry } from '../.vitepress/topic-task-data'

const folder = 'agent'

const page = {
  "parent": { "title": "专题总览", "href": "/learn/topics.html" },
  "section": "领域专题",
  "title": "Agent 基础设施",
  "description": "追踪模型调用、工具执行和上下文如何组成一个可观察、可评测的多步任务。",
  "start": topicTaskEntry(folder, 0),
  "intro": "/topic_discussion/agent/intro.html",
  "next": [2, 3, 4, 6].map(number => topicTaskEntry(folder, number)),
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
    "caption": "先跑通轨迹与执行环境，再沿导读进入跨专题的调度和评测练习。"
  }
}
</script>

<LearningLanding :page="page" />
