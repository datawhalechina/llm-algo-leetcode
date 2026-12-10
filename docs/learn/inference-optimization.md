---
layout: page
sidebar: false
title: 推理优化
description: 推理优化专题学习首页，从请求与测量基线进入解码、KV Cache 和服务调度。
footer: false
---

<script setup>
import LearningLanding from '../.vitepress/theme/LearningLanding.vue'

const page = {
  parent: { title: '专题总览', href: '/learn/topics.html' },
  section: '跨 Part 学习路线',
  title: '推理优化',
  description: '从一次请求出发，定位模型计算、缓存和调度中的等待，再在固定负载下验证优化收益。',
  start: {
    title: 'Task 0 · 推理请求与测量基线',
    href: '/topic_discussion/inference_optimization/01_request_path_and_metrics.html',
    description: '先走一遍请求链路，明确首词元延迟、吞吐和各阶段的测量口径。',
  },
  intro: '/topic_discussion/inference_optimization/intro.html',
  next: [
    { title: '弄清前向计算', href: '/topic_discussion/inference_optimization/02_prefill_and_attention_kernel.html', description: '查看模型前向、Attention 和算子执行，找出单次计算开销。' },
    { title: '学解码与缓存', href: '/topic_discussion/inference_optimization/03_decoding_strategies.html', description: '先看生成和投机验证，再进入 KV Cache 生命周期与复用。' },
    { title: '学批处理与调度', href: '/topic_discussion/inference_optimization/05_serving_scheduling_and_pd.html', description: '理解请求准入、连续批处理和 Prefill/Decode 阶段调度。' },
    { title: '验证推理服务方案', href: '/05_Integrated_Projects_and_Decisions/01_Inference_Service/index.html', description: '在 Part 05 固定负载，比较质量、延迟、吞吐和容量。' },
  ],
  resources: [
    { title: '推理实验环境与预检', href: '/topic_discussion/inference_optimization/quickstart.html' },
    { title: '推理实验资产表', href: '/topic_discussion/inference_optimization/experiment_assets.html' },
  ],
  map: {
    src: '/topic_discussion/inference_optimization/inference_optimization_roadmap.svg',
    alt: '推理优化学习顺序与共同测量基线',
    caption: '先建立可比较的请求基线，再根据瓶颈进入计算、生成、缓存和调度。完整的 Task 0–6 对照表见导读。',
  },
}
</script>

<LearningLanding :page="page" />
