---
layout: page
sidebar: false
title: 多模态与视觉推理
description: 从图像表示分别进入目标检测和视觉语言推理，并核对任务质量与执行成本。
footer: false
---

<script setup>
import LearningLanding from '../.vitepress/theme/LearningLanding.vue'

const page = {
  "parent": { "title": "专题总览", "href": "/learn/topics.html" },
  "section": "领域专题",
  "title": "多模态与视觉推理",
  "description": "从图像表示分别进入目标检测和视觉语言推理，并核对任务质量与执行成本。",
  "start": {
    "title": "理解视觉表示",
    "href": "/topic_discussion/multimodal/00_visual_representation_cnn_to_vit.html",
    "description": "先看图像如何变成特征图或视觉词元。"
  },
  "intro": "/topic_discussion/multimodal/intro.html",
  "next": [
    {
      "title": "走目标检测路线",
      "href": "/topic_discussion/multimodal/01_detection_yolo_to_detr.html",
      "description": "比较从特征到框和类别的输出路径。"
    },
    {
      "title": "走视觉语言模型路线",
      "href": "/topic_discussion/multimodal/03_vlm_architecture_and_input_contract.html",
      "description": "追踪图像编码、连接器与实际模型输入。"
    },
    {
      "title": "定位多模态推理瓶颈",
      "href": "/topic_discussion/multimodal/05_multimodal_profiling_and_deployment.html",
      "description": "分段观察预处理、编码和生成的延迟。"
    }
  ],
  "resources": [
    {
      "title": "多模态问题链",
      "href": "/topic_discussion/multimodal/walkthrough.html"
    },
    {
      "title": "实验资产表",
      "href": "/topic_discussion/multimodal/experiment_assets.html"
    }
  ],
  "map": {
    "src": "/topic_discussion/multimodal/multimodal_overview.svg",
    "alt": "多模态与视觉推理学习地图",
    "caption": "两条路线共享视觉编码基础，分别验证检测和图文生成质量。"
  }
}
</script>

<LearningLanding :page="page" />
