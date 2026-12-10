---
layout: page
sidebar: false
title: 专题总览
description: 按学习目标查找模型之下的 13 个专题。
footer: false
---

<script setup>
import LearningLanding from '../.vitepress/theme/LearningLanding.vue'

const page = {
  section: '按方向学习',
  title: '专题总览',
  description: '先按要解决的问题选一条主路线。遇到前置知识缺口，可以回补基础；做具体工程或领域任务时，再按需选对应专题。',
  intro: '/topic_discussion/intro.html',
  introLabel: '查看完整专题导读',
  sections: [
    {
      title: '五条主学习路线',
      entries: [
        { title: '模型架构与训练', href: '/learn/model-architecture-and-training.html', description: '追踪 Transformer 前向、梯度与参数更新。' },
        { title: '后训练优化', href: '/learn/post-training-optimization.html', description: '按示范、偏好或奖励选择更新方法，再独立评测。' },
        { title: '推理优化', href: '/learn/inference-optimization.html', description: '定位请求的计算、缓存与调度开销。' },
        { title: '性能优化', href: '/learn/performance-optimization.html', description: '建立基线、诊断瓶颈，再复测候选方案。' },
        { title: '算子优化', href: '/learn/operator-optimization.html', description: '比较编译、内核与运行时改动的完整收益。' },
      ],
    },
    {
      title: '基础支撑专题',
      entries: [
        { title: '模型架构演进', href: '/learn/llm-architecture-evolution.html', description: '理解解码器、注意力、专家和记忆结构的变化。' },
        { title: '反向传播与训练机制', href: '/learn/backpropagation-training-mechanism.html', description: '核对梯度、有效更新和训练状态。' },
      ],
    },
    {
      title: '横向工程专题',
      entries: [
        { title: '量化与压缩', href: '/learn/quantization-compression.html', description: '比较低精度表示的误差、容量和执行条件。' },
        { title: '通信与并行', href: '/learn/communication-parallelism.html', description: '查看多设备切分、同步等待和扩展代价。' },
        { title: '数据工程与模型评测', href: '/learn/data-engineering.html', description: '准备可追溯的数据并用独立任务评测。' },
        { title: '模型部署与异构执行', href: '/learn/deployment-heterogeneous.html', description: '检查产物、运行时、目标设备与回退条件。' },
      ],
    },
    {
      title: '领域专题',
      entries: [
        { title: 'Agent 基础设施', href: '/learn/agent.html', description: '追踪多步任务的工具执行、状态与评测。' },
        { title: '多模态与视觉推理', href: '/learn/multimodal.html', description: '从视觉表示进入目标检测或视觉语言模型。' },
      ],
    },
  ],
  resources: [],
  map: {
    src: '/topic_discussion/topic_discussion_overview.svg',
    alt: '五条主路线、支撑专题与综合项目的关系',
    caption: '从主路线选目标，再按需选用支撑专题和综合项目。',
  },
}
</script>

<LearningLanding :page="page" />
