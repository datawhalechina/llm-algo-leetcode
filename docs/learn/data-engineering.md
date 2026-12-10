---
layout: page
sidebar: false
title: 数据工程与模型评测
description: 这条路线说明怎样为训练、检索和评测准备数据，保留数据来源，并用独立任务比较模型表现。
footer: false
---

<script setup>
import LearningLanding from '../.vitepress/theme/LearningLanding.vue'
import { topicTaskEntry, topicTaskSections } from '../.vitepress/topic-task-data'

const folder = 'data_engineering'

const page = {
  "parent": { "title": "专题总览", "href": "/learn/topics.html" },
  "section": "横向工程专题",
  "title": "数据工程与模型评测",
  "description": "这条路线说明怎样为训练、检索和评测准备数据，保留数据来源，并用独立任务比较模型表现。",
  "start": topicTaskEntry(folder, 0),
  "intro": "/topic_discussion/data_engineering/intro.html",
  "sections": topicTaskSections(folder),
  "resources": [
    {
      "title": "数据工程问题链",
      "href": "/topic_discussion/data_engineering/walkthrough.html"
    },
    {
      "title": "实验资产表",
      "href": "/topic_discussion/data_engineering/experiment_assets.html"
    }
  ],
  "map": {
    "src": "/topic_discussion/data_engineering/data_engineering_roadmap.svg",
    "alt": "数据工程与模型评测学习地图",
    "caption": "学习地图说明同一批原始记录怎样处理成训练样本、检索索引或评测题目。"
  }
}
</script>

<LearningLanding :page="page" />
