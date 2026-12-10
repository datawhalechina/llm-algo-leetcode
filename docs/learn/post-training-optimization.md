---
layout: page
sidebar: false
title: 后训练优化
description: 从想改变的模型行为出发，选择监督、偏好或奖励信号，再用独立评测检验改动。
footer: false
---

<script setup>
import LearningLanding from '../.vitepress/theme/LearningLanding.vue'

const page = {
  "parent": { "title": "专题总览", "href": "/learn/topics.html" },
  "section": "跨 Part 学习路线",
  "title": "后训练优化",
  "description": "从想改变的模型行为出发，选择监督、偏好或奖励信号，再用独立评测检验改动。",
  "start": {
    "title": "SFT 数据与损失",
    "href": "/topic_discussion/post_training_optimization/01_sft_data_and_loss.html",
    "description": "先看哪些词元参与监督，以及如何核对训练样本与损失。"
  },
  "intro": "/topic_discussion/post_training_optimization/intro.html",
  "next": [
    {
      "title": "选 LoRA 的更新范围",
      "href": "/topic_discussion/post_training_optimization/02_lora_peft_design.html",
      "description": "理解可训练参数、注入位置与更新代价。"
    },
    {
      "title": "比较偏好优化与强化学习",
      "href": "/topic_discussion/post_training_optimization/05_dpo_and_preference_optimization.html",
      "description": "从成对偏好入手，再按目标了解奖励与在线轨迹。"
    },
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
    "alt": "后训练优化学习地图",
    "caption": "路线图串起训练信号、更新方法与采用判断。"
  }
}
</script>

<LearningLanding :page="page" />
