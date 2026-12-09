---
layout: page
sidebar: false
title: Agent 基础设施
description: 追踪模型调用、工具执行和上下文如何组成一个可观察、可评测的多步任务。
footer: false
---

<script setup>
import LearningLanding from '../.vitepress/theme/LearningLanding.vue'

const page = {
  "parent": { "title": "专题总览", "href": "/learn/topics.html" },
  "section": "领域专题",
  "title": "Agent 基础设施",
  "description": "追踪模型调用、工具执行和上下文如何组成一个可观察、可评测的多步任务。",
  "start": {
    "title": "拆解智能体任务与轨迹",
    "href": "/topic_discussion/agent/00_agent_workload_and_trace.html",
    "description": "先把一次任务拆成模型调用、工具调用和可见的状态变化。"
  },
  "intro": "/topic_discussion/agent/intro.html",
  "next": [
    {
      "title": "组织轨迹数据",
      "href": "/topic_discussion/agent/01_agent_trajectory_data.html",
      "description": "记录工具请求、结果和失败原因，支持复查与评测。"
    },
    {
      "title": "理解沙盒执行",
      "href": "/topic_discussion/agent/02_agent_sandbox_environment.html",
      "description": "核对工具可用范围、运行环境和失败处理。"
    }
  ],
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
