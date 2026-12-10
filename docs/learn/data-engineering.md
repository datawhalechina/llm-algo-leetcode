---
layout: page
sidebar: false
title: 数据工程与模型评测
description: 为训练、检索和评测建立可追溯的数据，再用独立任务判断模型表现。
footer: false
---

<script setup>
import LearningLanding from '../.vitepress/theme/LearningLanding.vue'

const page = {
  "parent": { "title": "专题总览", "href": "/learn/topics.html" },
  "section": "横向工程专题",
  "title": "数据工程与模型评测",
  "description": "为训练、检索和评测建立可追溯的数据，再用独立任务判断模型表现。",
  "start": {
    "title": "界定数据生命周期",
    "href": "/topic_discussion/data_engineering/00_data_lifecycle_and_contract.html",
    "description": "先写清数据要支持的任务、保留字段和版本。"
  },
  "intro": "/topic_discussion/data_engineering/intro.html",
  "next": [
    {
      "title": "做清洗与质量检查",
      "href": "/topic_discussion/data_engineering/02_cleaning_quality_chain.html",
      "description": "记录清洗规则，并检查样本质量变化。"
    },
    {
      "title": "准备后训练数据",
      "href": "/topic_discussion/data_engineering/05_post_training_data_interfaces.html",
      "description": "按监督、偏好或工具轨迹核对数据接口。"
    },
    {
      "title": "组织检索数据",
      "href": "/topic_discussion/data_engineering/07_retrieval_chunks_and_index_updates.html",
      "description": "保留切块与原文的关系，并处理索引更新。"
    },
    {
      "title": "比较评测与回归",
      "href": "/topic_discussion/data_engineering/10_baseline_comparison_and_regression.html",
      "description": "用固定任务和评分口径找出能力变化。"
    }
  ],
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
