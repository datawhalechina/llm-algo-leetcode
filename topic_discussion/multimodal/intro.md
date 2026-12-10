# 多模态与视觉推理（Multimodal and Vision Inference）

图像编码后的特征可用于目标检测，也可用于视觉语言模型。Task 0 介绍图像编码，Task 1–2 讨论检测，Task 3–4 讨论图文输入和缓存，Task 5–6 比较各自的输出质量、耗时和部署条件。

## 学习路线

| 任务 | 要理解的问题 | 学习入口 |
| --- | --- | --- |
| Task 0 | 像素怎样变成可计算、可计量的视觉表示？ | [从像素到视觉表示](https://hugging-infra.datawhale.cc/learn/multimodal/task-0.html) |
| Task 1 | 密集候选与集合预测怎样改变标签、匹配和后处理？ | [目标检测的输入与输出](https://hugging-infra.datawhale.cc/learn/multimodal/task-1.html) |
| Task 2 | 实时检测候选怎样在固定数据、输入和运行时下比较？ | [实时检测候选对照](https://hugging-infra.datawhale.cc/learn/multimodal/task-2.html) |
| Task 3 | 视觉特征怎样通过连接器进入语言模型上下文？ | [VLM 的视觉输入与融合](https://hugging-infra.datawhale.cc/learn/multimodal/task-3.html) |
| Task 4 | 图像请求怎样改变输入准备、预填充、缓存和解码？ | [多模态请求与缓存](https://hugging-infra.datawhale.cc/learn/multimodal/task-4.html) |
| Task 5 | 检测或 VLM 请求的延迟、显存与失败来自哪个阶段？ | [多模态性能归因](https://hugging-infra.datawhale.cc/learn/multimodal/task-5.html) |
| Task 6 | 候选怎样同时通过质量、性能、容量和部署兼容门槛？ | [比较多模态部署方案](https://hugging-infra.datawhale.cc/learn/multimodal/task-6.html) |

## 按需查阅

[问题链](./walkthrough.md)串起正文中的机制。[判断手册](./casebook.md)按常见现象整理排查线索。[实验资产表](./experiment_assets.md)汇总运行环境、样本和结果位置。

[检测与视觉语言模型路线图](../../docs/public/topic_discussion/multimodal/multimodal_overview.svg) · [多模态知识图](../../docs/public/topic_discussion/multimodal/multimodal_knowledge_map.svg)。
