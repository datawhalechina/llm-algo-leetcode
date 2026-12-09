---
layout: page
sidebar: false
title: 模型部署与异构执行
description: 把模型产物、目标设备和执行后端接成可复测、可回退的部署方案。
footer: false
---

<script setup>
import LearningLanding from '../.vitepress/theme/LearningLanding.vue'

const page = {
  "parent": { "title": "专题总览", "href": "/learn/topics.html" },
  "section": "横向工程专题",
  "title": "模型部署与异构执行",
  "description": "把模型产物、目标设备和执行后端接成可复测、可回退的部署方案。",
  "start": {
    "title": "明确产物与部署约束",
    "href": "/topic_discussion/deployment_heterogeneous/01_model_artifact_and_deployment_contract.html",
    "description": "先核对模型身份、精度、目标设备与质量门槛。"
  },
  "intro": "/topic_discussion/deployment_heterogeneous/intro.html",
  "next": [
    {
      "title": "检查后端兼容性",
      "href": "/topic_discussion/deployment_heterogeneous/02_backend_compatibility_and_single_node_execution.html",
      "description": "验证可加载、走哪条执行路径以及输出是否符合预期。"
    },
    {
      "title": "追踪设备间的数据",
      "href": "/topic_discussion/deployment_heterogeneous/03_device_coordination_and_data_path.html",
      "description": "观察权重、输入和中间状态的放置与搬运。"
    },
    {
      "title": "准备发布与回退",
      "href": "/topic_discussion/deployment_heterogeneous/05_observability_regression_and_release.html",
      "description": "固定负载和门槛，记录异常、回归与回退条件。"
    },
    {
      "title": "比较端云放置",
      "href": "/topic_discussion/deployment_heterogeneous/08_edge_cloud_placement_and_handoff.html",
      "description": "在容量、延迟、传输和成本之间作选择。"
    }
  ],
  "resources": [
    {
      "title": "实验环境与预检",
      "href": "/topic_discussion/deployment_heterogeneous/quickstart.html"
    },
    {
      "title": "实验资产表",
      "href": "/topic_discussion/deployment_heterogeneous/experiment_assets.html"
    }
  ],
  "map": {
    "src": "/topic_discussion/deployment_heterogeneous/deployment_heterogeneous_roadmap.svg",
    "alt": "模型部署与异构执行学习地图",
    "caption": "先核对产物和执行，再评估服务拓扑与交付条件。"
  }
}
</script>

<LearningLanding :page="page" />
