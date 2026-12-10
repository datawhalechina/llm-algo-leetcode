---
layout: page
sidebar: false
title: 模型架构与训练
description: 从解码器前向出发，追踪预测怎样形成，以及损失怎样经过反向传播变成一次有效更新。
footer: false
---

<script setup>
import LearningLanding from '../.vitepress/theme/LearningLanding.vue'

const page = {
  "parent": { "title": "专题总览", "href": "/learn/topics.html" },
  "section": "跨 Part 学习路线",
  "title": "模型架构与训练",
  "description": "从解码器前向出发，追踪预测怎样形成，以及损失怎样经过反向传播变成一次有效更新。",
  "start": {
    "title": "Task 0 · 从前向走到损失",
    "href": "/topic_discussion/model_architecture_and_training/intro.html#task-0-forward-and-loss",
    "description": "先跟踪解码器输出，再看哪些预测位置参与损失。"
  },
  "intro": "/topic_discussion/model_architecture_and_training/intro.html",
  "next": [
    {
      "title": "学注意力与历史表示",
      "href": "/topic_discussion/llm_architecture_evolution/04_attention_evolution.html",
      "description": "比较不同的注意力头与键值表示。"
    },
    {
      "title": "追踪 Transformer 反向",
      "href": "/topic_discussion/backpropagation_training_mechanism/02_autograd_and_transformer_backward.html",
      "description": "从计算图找到梯度流向和反向需要的中间量。"
    },
    {
      "title": "检查一次参数更新",
      "href": "/topic_discussion/backpropagation_training_mechanism/03_loss_reduction_gradient_accumulation_effective_update.html",
      "description": "把损失归约、梯度累积和有效更新接起来。"
    }
  ],
  "resources": [
    {
      "title": "从模型结构到一次训练更新",
      "href": "/topic_discussion/model_architecture_and_training/walkthrough.html"
    },
    {
      "title": "Part 02 PyTorch 热身",
      "href": "/02_PyTorch_Algorithms/00_PyTorch_Warmup.html"
    }
  ],
  "map": {
    "src": "/topic_discussion/model_architecture_and_training/model_architecture_training_route.svg",
    "alt": "模型架构与训练学习地图",
    "caption": "从前向和损失进入训练。注意力、专家与混合记忆是按兴趣或问题选择的结构分支。"
  }
}
</script>

<LearningLanding :page="page" />
