---
layout: page
sidebar: false
title: PyTorch 算法实战
description: Part 02 的学习首页，从 Decoder 组件与注意力开始，用 Notebook 理解模型、训练和推理。
footer: false
---

<script setup>
import LearningLanding from '../.vitepress/theme/LearningLanding.vue'

const page = {
  section: 'Part 02',
  title: 'PyTorch 算法实战',
  description: '用可运行的 Notebook 搭出模型组件，验证训练与推理机制，再到项目中测量和比较方案。',
  start: {
    title: '2.1 · Decoder 组件与注意力',
    href: '/02_PyTorch_Algorithms/2_1.html',
    description: '第一次进入 Part 02，从张量输入、归一化和注意力开始。基础练习可用 CPU。',
  },
  intro: '/02_PyTorch_Algorithms/intro.html',
  next: [
    { title: '理解模型架构', href: '/02_PyTorch_Algorithms/2_2.html', description: '把组件装成 Transformer Block，再看专家和状态机制。' },
    { title: '动手学训练', href: '/02_PyTorch_Algorithms/2_3.html', description: '从反向传播和参数更新进入训练，再接 SFT 和偏好优化。' },
    { title: '动手学推理', href: '/02_PyTorch_Algorithms/2_6.html', description: '先看模型怎样执行前向和推进生成，再进入缓存与调度。' },
    { title: '用项目检验所学', href: '/02_PyTorch_Algorithms/2_10.html', description: '选一个训练、推理或系统项目，固定条件后比较方案。' },
  ],
  resources: [
    { title: 'CPU 环境与 Notebook 启动', href: '/guide.html#base-cpu' },
    { title: '项目结果与证据说明', href: '/part02_result_assets.html' },
  ],
  map: {
    src: '/02_PyTorch_Algorithms/part02_learning_map.svg',
    alt: 'Part 02 PyTorch 大模型算法实战知识地图',
    caption: '知识地图展示 Part 02 各学习组的关系。按一个目标进入后，再用完整导读找相关小节。',
  },
}
</script>

<LearningLanding :page="page" />
