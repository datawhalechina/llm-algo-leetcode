import type { TopicTask } from './topic-task-data'

export const multimodalTasks: readonly TopicTask[] = [
  {
    number: 0,
    title: "从像素到视觉表示",
    goal: "理解图像如何变成卷积特征或视觉 token，以及输入尺寸怎样影响计算。",
    reading: [
      {
        title: "从 CNN 到 ViT 的视觉表示",
        href: "/topic_discussion/multimodal/00_visual_representation_cnn_to_vit.html",
        description: "正文比较卷积特征图和图像切块后的视觉 token。",
      },
    ],
    practice: [
      {
        title: "NumPy 与 Einsum",
        href: "/00_Prerequisites/02_NumPy_and_Einsum.html",
        description: "Notebook 提供检查形状和张量运算的入门例子。",
      },
      {
        title: "视觉表示问题链",
        href: "/topic_discussion/multimodal/walkthrough.html#图像怎样变成视觉表示",
        description: "这一节用同一张图片说明尺寸和分块方式怎样改变输出的视觉特征。",
      },
    ],
    completion: "能追踪一张图的张量形状，说明分辨率变化带来的表示和计算差异。",
  },
  {
    number: 1,
    title: "目标检测的输入与输出",
    goal: "比较密集候选和集合预测产生结果的方式，以及标签、匹配和后处理的差异。",
    reading: [
      {
        title: "从 YOLO 到 DETR 的检测输出",
        href: "/topic_discussion/multimodal/01_detection_yolo_to_detr.html",
        description: "正文比较密集候选、候选筛选和一对一匹配。",
      },
      {
        title: "从输入到检测结果",
        href: "/topic_discussion/multimodal/walkthrough.html#检测分支怎样形成对象集合",
        description: "问题链把标注、匹配、筛选和评测联系起来。",
      },
    ],
    completion: "能说明一种检测模型如何形成对象集合，并把结果对应到 AP、AR 等评测指标。",
  },
  {
    number: 2,
    title: "实时检测候选对照",
    goal: "在固定数据、输入尺寸和运行时下比较实时检测方案，理解质量和延迟如何权衡。",
    reading: [
      {
        title: "实时 DETR 的演进",
        href: "/topic_discussion/multimodal/02_realtime_detr_evolution.html",
        description: "正文解释实时检测在编码、选择和推理开销上的取舍。",
      },
      {
        title: "可重复性能基线",
        href: "/topic_discussion/performance_optimization/methods/02_reproducible_baseline.html",
        description: "方法篇说明怎样固定工作负载和环境，得到可复测的对照。",
      },
    ],
    completion: "能说明两组实时检测数据何时可以比较，以及预处理或后处理差异怎样影响结论。",
  },
  {
    number: 3,
    title: "VLM 的视觉输入与融合",
    goal: "理解视觉特征怎样由连接器进入语言模型上下文，以及拼接或交互如何改变注意力工作量。",
    reading: [
      {
        title: "视觉语言模型架构与输入",
        href: "/topic_discussion/multimodal/03_vlm_architecture_and_input_contract.html",
        description: "正文说明视觉编码器、连接器和语言模型如何衔接。",
      },
      {
        title: "视觉特征如何进入上下文",
        href: "/topic_discussion/multimodal/walkthrough.html#vlm-分支怎样进入语言模型上下文",
        description: "问题链说明输入模板与视觉表示怎样共同决定最终序列。",
      },
    ],
    practice: [
      {
        title: "MHA 与 GQA",
        href: "/02_PyTorch_Algorithms/04_Attention_MHA_GQA.html",
        description: "Notebook 可用来核对融合后的序列长度怎样进入 Attention 的形状与计算。",
      },
    ],
    completion: "能从一条图文样本追踪视觉 token、文本 token 和融合后的输入。",
  },
  {
    number: 4,
    title: "多模态请求与缓存",
    goal: "追踪图像读取、视觉编码、预填充和解码，理解这些阶段保存的状态各自何时可复用。",
    reading: [
      {
        title: "VLM 工作负载与缓存",
        href: "/topic_discussion/multimodal/04_vlm_workload_and_cache.html",
        description: "正文把视觉输入、预填充、解码和状态复用放进一条请求链路。",
      },
      {
        title: "推理请求路径与指标",
        href: "/topic_discussion/inference_optimization/01_request_path_and_metrics.html",
        description: "正文说明排队、首词元和后续生成分别怎样计时，方便区分图文请求额外的图像处理耗时。",
      },
    ],
    completion: "能分开记录视觉输入与文本解码的成本，并指出缓存复用依赖的输入条件。",
  },
  {
    number: 5,
    title: "多模态性能归因",
    goal: "在检测或视觉语言请求中定位延迟、峰值显存和失败分别出现在哪个阶段。",
    reading: [
      {
        title: "多模态剖析与部署",
        href: "/topic_discussion/multimodal/05_multimodal_profiling_and_deployment.html",
        description: "正文讨论如何把预处理、推理、传输和后处理分开测量。",
      },
      {
        title: "怎样定位检测和 VLM 的关键路径",
        href: "/topic_discussion/multimodal/walkthrough.html#两条分支怎样定位关键路径",
        description: "问题链用两类请求对照相同指标在不同阶段的含义。",
      },
    ],
    practice: [
      {
        title: "PyTorch 性能剖析基础",
        href: "/00_Prerequisites/17_PyTorch_Profiling_Basics.html",
        description: "Notebook 展示怎样采集时间线和识别耗时操作。",
      },
    ],
    completion: "能从一段执行时间线指出限制端到端性能的阶段，并说明测量中包含哪些操作。",
  },
  {
    number: 6,
    title: "比较多模态部署方案",
    goal: "结合任务质量、服务性能、容量与后端兼容性比较候选。",
    reading: [
      {
        title: "多模态交付决策",
        href: "/topic_discussion/multimodal/06_multimodal_delivery_decision.html",
        description: "正文用准确率、延迟和显存比较方案，并说明哪些情况下需要降低输入规格或重新测试。",
      },
      {
        title: "怎样比较检测和图文模型的部署结果",
        href: "/topic_discussion/multimodal/walkthrough.html#分支内证据怎样形成交付判断",
        description: "例子分别比较检测准确率和图文回答质量，再看延迟和显存能否满足运行要求。",
      },
    ],
    choices: [
      {
        title: "数据和工作负载资产",
        href: "/topic_discussion/multimodal/experiment_assets.html#数据与工作负载角色",
        description: "资产表列出质量验证和性能验证所用的样本及运行条件。",
      },
    ],
    completion: "能用检测准确率或图文回答质量，结合延迟和显存，说明一个方案适合哪些任务、在哪些输入条件下会失败，以及还缺哪些测量。",
  },
]
