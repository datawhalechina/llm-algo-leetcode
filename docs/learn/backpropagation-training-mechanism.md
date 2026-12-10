---
layout: page
sidebar: false
title: 反向传播与训练机制
description: 检查梯度怎样产生和汇合，参数怎样正确更新，以及训练状态何时驻留。
footer: false
---

<script setup>
import LearningLanding from '../.vitepress/theme/LearningLanding.vue'
import { topicTaskEntry } from '../.vitepress/topic-task-data'

const folder = 'backpropagation_training_mechanism'

const page = {
  "parent": { "title": "专题总览", "href": "/learn/topics.html" },
  "section": "基础支撑专题",
  "title": "反向传播与训练机制",
  "description": "检查梯度怎样产生和汇合，参数怎样正确更新，以及训练状态何时驻留。",
  "start": topicTaskEntry(folder, 0),
  "intro": "/topic_discussion/backpropagation_training_mechanism/intro.html",
  "next": [1, 3, 5].map(number => topicTaskEntry(folder, number)),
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
