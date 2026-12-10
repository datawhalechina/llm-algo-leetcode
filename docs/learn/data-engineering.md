---
layout: page
sidebar: false
title: 数据工程与模型评测
description: 为训练、检索和评测建立可追溯的数据，再用独立任务判断模型表现。
footer: false
---

<script setup>
import LearningLanding from '../.vitepress/theme/LearningLanding.vue'
import { topicTaskEntry } from '../.vitepress/topic-task-data'

const folder = 'data_engineering'

const page = {
  "parent": { "title": "专题总览", "href": "/learn/topics.html" },
  "section": "横向工程专题",
  "title": "数据工程与模型评测",
  "description": "为训练、检索和评测建立可追溯的数据，再用独立任务判断模型表现。",
  "start": topicTaskEntry(folder, 0),
  "intro": "/topic_discussion/data_engineering/intro.html",
  "next": [2, 4, 5, 6].map(number => topicTaskEntry(folder, number)),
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
    "caption": "从数据契约追溯到下游验证，按用途选训练、检索或评测分支。"
  }
}
</script>

<LearningLanding :page="page" />
