---
layout: page
sidebar: false
title: 后训练优化
description: 这条路线比较示范、偏好和奖励怎样改变模型的回答，并用独立评测检查效果。
footer: false
---

<script setup>
import LearningLanding from '../.vitepress/theme/LearningLanding.vue'
import { topicTaskEntry, topicTaskSections } from '../.vitepress/topic-task-data'

const folder = 'post_training_optimization'

const page = {
  "parent": { "title": "专题总览", "href": "/learn/topics.html" },
  "section": "跨 Part 学习路线",
  "title": "后训练优化",
  "description": "这条路线比较示范、偏好和奖励怎样改变模型的回答，并用独立评测检查效果。",
  "start": topicTaskEntry(folder, 0, '一组复现的失败样本用于比较提示、检索、工具和参数更新。'),
  "intro": "/topic_discussion/post_training_optimization/intro.html",
  "sections": topicTaskSections(folder),
  "resources": [
    {
      "title": "实验环境与预检",
      "href": "/topic_discussion/post_training_optimization/quickstart.html"
    },
    {
      "title": "实验资产表",
      "href": "/topic_discussion/post_training_optimization/experiment_assets.html"
    }
  ],
  "map": {
    "src": "/topic_discussion/post_training_optimization/post_training_roadmap.svg",
    "alt": "后训练路线图，从复测失败到选择改进办法，再做独立评测",
    "caption": "图中从回答失败的例子出发，比较改提示、接工具和训练模型，并列出每种训练方法用到的反馈。"
  }
}
</script>

<LearningLanding :page="page" />
