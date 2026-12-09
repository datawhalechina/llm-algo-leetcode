---
layout: page
sidebar: false
title: 算子优化
description: 从算子的数值语义和运行轨迹出发，选择图融合、内核实现或运行时改动。
footer: false
---

<script setup>
import LearningLanding from '../.vitepress/theme/LearningLanding.vue'

const page = {
  "parent": { "title": "专题总览", "href": "/learn/topics.html" },
  "section": "跨 Part 学习路线",
  "title": "算子优化",
  "description": "从算子的数值语义和运行轨迹出发，选择图融合、内核实现或运行时改动。",
  "start": {
    "title": "确定优化对象与基线",
    "href": "/topic_discussion/operator_optimization/01_optimization_targets_and_baselines.html",
    "description": "先用同输入的参考实现核对输出，再看时间花在哪里。"
  },
  "intro": "/topic_discussion/operator_optimization/intro.html",
  "next": [
    {
      "title": "看图编译与融合",
      "href": "/topic_discussion/operator_optimization/02_graph_compilation_and_fusion.html",
      "description": "判断哪些中间结果或任务提交可以省掉。"
    },
    {
      "title": "分析内核与访存",
      "href": "/topic_discussion/operator_optimization/03_kernel_semantics_and_memory.html",
      "description": "从形状、访存和工作集定位计算内核的限制。"
    },
    {
      "title": "测量和调优",
      "href": "/topic_discussion/operator_optimization/05_measurement_profiling_and_autotuning.html",
      "description": "用可比输入和稳定计时筛选候选配置。"
    },
    {
      "title": "复测完整调用",
      "href": "/topic_discussion/operator_optimization/07_integration_benchmarking_and_adoption.html",
      "description": "检验局部提速能否传递到目标负载。"
    }
  ],
  "resources": [
    {
      "title": "实验环境与预检",
      "href": "/topic_discussion/operator_optimization/quickstart.html"
    },
    {
      "title": "实验资产表",
      "href": "/topic_discussion/operator_optimization/experiment_assets.html"
    }
  ],
  "map": {
    "src": "/topic_discussion/operator_optimization/operator_optimization_overview.svg",
    "alt": "算子优化学习地图",
    "caption": "在共同基线下选择干预层，再用完整调用验证。"
  }
}
</script>

<LearningLanding :page="page" />
