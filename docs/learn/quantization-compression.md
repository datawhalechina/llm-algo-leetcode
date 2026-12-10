---
layout: page
sidebar: false
title: 量化与压缩
description: 判断哪些状态适合低精度表示，并核对误差、质量与实际执行路径。
footer: false
---

<script setup>
import LearningLanding from '../.vitepress/theme/LearningLanding.vue'
import { topicTaskPath } from '../.vitepress/topic-task-data'

const page = {
  "parent": { "title": "专题总览", "href": "/learn/topics.html" },
  "section": "横向工程专题",
  "title": "量化与压缩",
  "description": "判断哪些状态适合低精度表示，并核对误差、质量与实际执行路径。",
  "start": {
    "title": "Task 0 · 找到量化对象与误差来源",
    "href": topicTaskPath('quantization_compression', 0) + '.html',
    "description": "这一任务区分权重、激活、训练状态和 KV Cache，说明量化分别能省什么资源。"
  },
  "intro": "/topic_discussion/quantization_compression/intro.html",
  "next": [
    {
      "title": "理解校准与量化时机",
      "href": "/topic_discussion/quantization_compression/02_ptq_and_qat_timing.html",
      "description": "比较训练后量化与量化感知训练的输入和成本。"
    },
    {
      "title": "研究低比特适配",
      "href": "/topic_discussion/quantization_compression/03_low_bit_training_adaptation.html",
      "description": "看低比特底座怎样与可训练适配器协作。"
    },
    {
      "title": "研究 FP8 与缓存量化",
      "href": "/topic_discussion/quantization_compression/05_fp8_and_kv_cache_quantization.html",
      "description": "核对低精度状态的容量、精度和后端条件。"
    },
    {
      "title": "验证部署候选",
      "href": "/topic_discussion/quantization_compression/06_deployment_and_benchmark_decision.html",
      "description": "固定负载，核对质量、显存和实际后端。"
    }
  ],
  "resources": [
    {
      "title": "实验环境与预检",
      "href": "/topic_discussion/quantization_compression/quickstart.html"
    },
    {
      "title": "实验资产表",
      "href": "/topic_discussion/quantization_compression/experiment_assets.html"
    }
  ],
  "map": {
    "src": "/topic_discussion/quantization_compression/quantization_strategy_map.svg",
    "alt": "量化与压缩路线图，从对象与误差出发，分训练与推理两条路线，最后验证效果",
    "caption": "先确认要压哪一块，再按训练或推理目标选择方法。"
  }
}
</script>

<LearningLanding :page="page" />
