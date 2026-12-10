---
layout: page
sidebar: false
title: 反向传播与训练机制
description: 这条路线解释梯度怎样从损失传回参数，以及参数、梯度和激活何时占用显存。
footer: false
---

<script setup>
import LearningLanding from '../.vitepress/theme/LearningLanding.vue'
import { topicTaskEntry, topicTaskSections } from '../.vitepress/topic-task-data'

const folder = 'backpropagation_training_mechanism'

const page = {
  "parent": { "title": "专题总览", "href": "/learn/topics.html" },
  "section": "基础支撑专题",
  "title": "反向传播与训练机制",
  "description": "这条路线解释梯度怎样从损失传回参数，以及参数、梯度和激活何时占用显存。",
  "start": topicTaskEntry(folder, 0),
  "intro": "/topic_discussion/backpropagation_training_mechanism/intro.html",
  "sections": topicTaskSections(folder),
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
    "caption": "学习地图把计算图、参数更新和显存占用放在一次训练步的时间线上。"
  }
}
</script>

<LearningLanding :page="page" />
