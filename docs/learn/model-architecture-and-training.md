---
layout: page
sidebar: false
title: 模型架构与训练
description: 这条路线解释解码器怎样生成预测、损失怎样产生梯度，以及优化器用梯度怎样更新参数。
footer: false
---

<script setup>
import LearningLanding from '../.vitepress/theme/LearningLanding.vue'
import { topicTaskEntry, topicTaskSections } from '../.vitepress/topic-task-data'

const folder = 'model_architecture_and_training'

const page = {
  "parent": { "title": "专题总览", "href": "/learn/topics.html" },
  "section": "跨 Part 学习路线",
  "title": "模型架构与训练",
  "description": "这条路线解释解码器怎样生成预测、损失怎样产生梯度，以及优化器用梯度怎样更新参数。",
  "start": topicTaskEntry(folder, 0),
  "intro": "/topic_discussion/model_architecture_and_training/intro.html",
  "sections": topicTaskSections(folder),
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
    "caption": "图中把预测、损失、反向传播和参数更新串起来，并标出注意力、专家和混合记忆的结构分支。"
  }
}
</script>

<LearningLanding :page="page" />
