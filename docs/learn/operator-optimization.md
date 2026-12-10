---
layout: page
sidebar: false
title: 算子优化
description: 从算子的数值语义和运行轨迹出发，选择图融合、内核实现或运行时改动。
footer: false
---

<script setup>
import LearningLanding from '../.vitepress/theme/LearningLanding.vue'
import { topicTaskPath } from '../.vitepress/topic-task-data'

const page = {
  "parent": { "title": "专题总览", "href": "/learn/topics.html" },
  "section": "跨 Part 学习路线",
  "title": "算子优化",
  "description": "从算子的数值语义和运行轨迹出发，选择图融合、内核实现或运行时改动。",
  "start": {
    "title": "Task 0 · 从向量加法做起",
    "href": topicTaskPath('operator_optimization', 0) + '.html',
    "description": "向量加法练习用相同输入比较 PyTorch 和 Triton 的输出，计时部分可选。"
  },
  "intro": "/topic_discussion/operator_optimization/intro.html",
  "nextTitle": "按瓶颈选择入口",
  "next": [
    {
      "title": "中间读写或启动次数多",
      "href": "/topic_discussion/operator_optimization/02_graph_compilation_and_fusion.html",
      "description": "看图编译与融合怎样减少中间结果的读写和内核启动。"
    },
    {
      "title": "单个内核计算或访存受限",
      "href": "/topic_discussion/operator_optimization/03_kernel_semantics_and_memory.html",
      "description": "从数据布局、访存和工作集入手，判断该改分块、归约还是访问方式。"
    },
    {
      "title": "不知道哪个配置更合适",
      "href": "/topic_discussion/operator_optimization/05_measurement_profiling_and_autotuning.html",
      "description": "用相同输入和稳定计时比较候选配置。"
    },
    {
      "title": "传输、提交或显存管理有开销",
      "href": "/topic_discussion/operator_optimization/06_cuda_execution_and_runtime_constraints.html",
      "description": "沿主机到设备的调用路径核对等待和缓冲区何时可用。"
    },
    {
      "title": "局部变快，完整调用收益不明",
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
    },
    {
      "title": "完整 Task 0–6 路线图",
      "href": "/topic_discussion/operator_optimization/operator_optimization_task_route.svg"
    }
  ]
}
</script>

<LearningLanding :page="page" />
