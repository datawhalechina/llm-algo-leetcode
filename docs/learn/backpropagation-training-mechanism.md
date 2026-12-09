---
layout: page
sidebar: false
title: 反向传播与训练机制
description: 检查梯度怎样产生和汇合，参数怎样正确更新，以及训练状态何时驻留。
footer: false
---

<script setup>
import LearningLanding from '../.vitepress/theme/LearningLanding.vue'

const page = {
  "parent": { "title": "专题总览", "href": "/learn/topics.html" },
  "section": "基础支撑专题",
  "title": "反向传播与训练机制",
  "description": "检查梯度怎样产生和汇合，参数怎样正确更新，以及训练状态何时驻留。",
  "start": {
    "title": "走完最小训练闭环",
    "href": "/topic_discussion/backpropagation_training_mechanism/01_training_loop_and_computation_graph.html",
    "description": "从前向、损失、反向走到参数写回，画出计算依赖。"
  },
  "intro": "/topic_discussion/backpropagation_training_mechanism/intro.html",
  "next": [
    {
      "title": "追踪梯度和保存张量",
      "href": "/topic_discussion/backpropagation_training_mechanism/02_autograd_and_transformer_backward.html",
      "description": "核对局部导数、梯度汇合和反向所需中间量。"
    },
    {
      "title": "核对有效更新",
      "href": "/topic_discussion/backpropagation_training_mechanism/03_loss_reduction_gradient_accumulation_effective_update.html",
      "description": "检查微批次贡献、损失归约和更新次数。"
    },
    {
      "title": "比较检查点与卸载",
      "href": "/topic_discussion/backpropagation_training_mechanism/05_checkpointing_and_offload.html",
      "description": "用重算和数据搬运换取显存，再检查正确性和时间。"
    }
  ],
  "resources": [
    {
      "title": "实验环境与预检",
      "href": "/topic_discussion/backpropagation_training_mechanism/quickstart.html"
    },
    {
      "title": "实验资产表",
      "href": "/topic_discussion/backpropagation_training_mechanism/experiment_assets.html"
    }
  ],
  "map": {
    "src": "/topic_discussion/backpropagation_training_mechanism/backprop_training_roadmap.svg",
    "alt": "反向传播与训练机制学习地图",
    "caption": "从计算图走到有效更新，再进入状态账本与内存取舍。"
  }
}
</script>

<LearningLanding :page="page" />
