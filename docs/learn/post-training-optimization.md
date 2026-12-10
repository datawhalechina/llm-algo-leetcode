---
layout: page
sidebar: false
title: 后训练优化
description: 从想改变的模型行为出发，选择监督、偏好或奖励信号，再用独立评测检验改动。
footer: false
---

<script setup>
import LearningLanding from '../.vitepress/theme/LearningLanding.vue'
import { topicTaskEntry } from '../.vitepress/topic-task-data'

const folder = 'post_training_optimization'

const page = {
  "parent": { "title": "专题总览", "href": "/learn/topics.html" },
  "section": "跨 Part 学习路线",
  "title": "后训练优化",
  "description": "从想改变的模型行为出发，选择监督、偏好或奖励信号，再用独立评测检验改动。",
  "start": topicTaskEntry(folder, 0, '一组复现的失败样本用于比较提示、检索、工具和参数更新。'),
  "intro": "/topic_discussion/post_training_optimization/intro.html",
  "next": [
    {
      "title": "选 LoRA 的更新范围",
      "href": "/topic_discussion/post_training_optimization/02_lora_peft_design.html",
      "description": "理解可训练参数、注入位置与更新代价。"
    },
    {
      "title": "已有回答偏好",
      "href": "/topic_discussion/post_training_optimization/05_dpo_and_preference_optimization.html",
      "description": "比较怎样用成对偏好或已有正负反馈改进模型输出。"
    },
    topicTaskEntry(folder, 4),
    {
      "title": "检查能力回归",
      "href": "/topic_discussion/post_training_optimization/10_evaluation_and_adoption_decision.html",
      "description": "使用独立任务集比较收益、失败和回滚条件。"
    }
  ],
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
    "caption": "先复测失败。需要训练时，再按手头的反馈选择方法。"
  }
}
</script>

<LearningLanding :page="page" />
