---
layout: page
sidebar: false
title: 通信与并行
description: 理解模型、状态和请求怎么分到多个设备，并判断通信和等待的代价。
footer: false
---

<script setup>
import LearningLanding from '../.vitepress/theme/LearningLanding.vue'

const page = {
  "parent": { "title": "专题总览", "href": "/learn/topics.html" },
  "section": "横向工程专题",
  "title": "通信与并行",
  "description": "理解模型、状态和请求怎么分到多个设备，并判断通信和等待的代价。",
  "start": {
    "title": "理解切分与集合通信",
    "href": "/topic_discussion/communication_parallelism/01_why_parallel_and_communication.html",
    "description": "先画出每个设备持有的对象和必须交换的数据。"
  },
  "intro": "/topic_discussion/communication_parallelism/intro.html",
  "next": [
    {
      "title": "拆分训练状态",
      "href": "/topic_discussion/communication_parallelism/03_state_sharding_and_zero.html",
      "description": "比较复制和分片下的显存、同步与恢复。"
    },
    {
      "title": "拆分模型计算",
      "href": "/topic_discussion/communication_parallelism/04_pipeline_and_tensor_parallel.html",
      "description": "看流水线阶段和张量切分引入哪些通信。"
    },
    {
      "title": "定位专家并行热点",
      "href": "/topic_discussion/communication_parallelism/05_expert_parallel_and_communication_hotspots.html",
      "description": "检查路由不均、跨卡数据交换和等待。"
    },
    {
      "title": "验证扩展收益",
      "href": "/topic_discussion/communication_parallelism/07_benchmark_and_parallel_decision.html",
      "description": "在固定工作量与数值条件下比较多卡方案。"
    }
  ],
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
