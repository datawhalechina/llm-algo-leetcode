---
layout: page
sidebar: false
title: 模型架构与训练
description: 从解码器前向出发，追踪预测怎样形成，以及损失怎样经过反向传播变成一次有效更新。
footer: false
---

<script setup>
import LearningLanding from '../.vitepress/theme/LearningLanding.vue'
import { topicTaskEntry } from '../.vitepress/topic-task-data'

const folder = 'model_architecture_and_training'

const page = {
  "parent": { "title": "专题总览", "href": "/learn/topics.html" },
  "section": "跨 Part 学习路线",
  "title": "模型架构与训练",
  "description": "从解码器前向出发，追踪预测怎样形成，以及损失怎样经过反向传播变成一次有效更新。",
  "start": topicTaskEntry(folder, 0),
  "intro": "/topic_discussion/model_architecture_and_training/intro.html",
  "next": [1, 4, 5].map(number => topicTaskEntry(folder, number)),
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
