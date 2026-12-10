---
layout: page
sidebar: false
title: 性能优化
description: 用可复现的负载定位时间、等待和显存瓶颈，并比较改动前后的完整结果。
footer: false
---

<script setup>
import LearningLanding from '../.vitepress/theme/LearningLanding.vue'

const page = {
  "parent": { "title": "专题总览", "href": "/learn/topics.html" },
  "section": "跨 Part 学习路线",
  "title": "性能优化",
  "description": "用可复现的负载定位时间、等待和显存瓶颈，并比较改动前后的完整结果。",
  "start": {
    "title": "定义问题并建立基线",
    "href": "/topic_discussion/performance_optimization/01_performance_problem_and_benchmark.html",
    "description": "先固定输入与测量条件，再按训练或推理选择基线练习。"
  },
  "intro": "/topic_discussion/performance_optimization/intro.html",
  "next": [
    {
      "title": "定位时间与等待",
      "href": "/topic_discussion/performance_optimization/02_observability_and_profiling.html",
      "description": "结合时间线区分计算、通信和等待。"
    },
    {
      "title": "核算训练显存",
      "href": "/topic_discussion/performance_optimization/03_training_memory_ledger.html",
      "description": "找出峰值时同时驻留的状态，并评估重算与卸载。"
    },
    {
      "title": "核算推理显存",
      "href": "/topic_discussion/performance_optimization/04_inference_memory_and_kv_cache.html",
      "description": "区分权重、工作区和随请求变化的 KV Cache。"
    },
    {
      "title": "复测组合方案",
      "href": "/topic_discussion/performance_optimization/07_end_to_end_performance_engineering.html",
      "description": "在同一质量门槛和负载下复测收益。"
    }
  ],
  "resources": [
    {
      "title": "测量与诊断方法",
      "href": "/topic_discussion/performance_optimization/methods/intro.html"
    },
    {
      "title": "测量资产表",
      "href": "/topic_discussion/performance_optimization/measurement_assets.html"
    }
  ],
  "map": {
    "src": "/topic_discussion/performance_optimization/performance_optimization_roadmap.svg",
    "alt": "性能优化学习地图",
    "caption": "训练和推理共用测量与诊断方法，单项复测后再比较组合收益。"
  }
}
</script>

<LearningLanding :page="page" />
