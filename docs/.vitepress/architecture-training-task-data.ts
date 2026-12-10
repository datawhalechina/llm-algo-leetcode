import type { TopicTask } from './topic-task-data'

export const architectureTrainingTasks: readonly TopicTask[] = [
  {
    number: 0,
    title: "从前向走到损失",
    goal: "解码器输出词表分数，训练用其中有目标的预测位置计算损失。两个专题的正文在这里接成一条链路。",
    reading: [
      {
        title: "架构演进 · 仅解码器主干",
        href: "/topic_discussion/llm_architecture_evolution/01_transformer_decoder.html",
        description: "这篇正文跟踪词元编号、隐状态和词表分数怎样逐层变化。",
      },
      {
        title: "问题链 · 前向怎样接到损失",
        href: "/topic_discussion/model_architecture_and_training/walkthrough.html#前向输出怎样成为参数的训练信号",
        description: "同一批有填充的序列展示哪些位置参与损失，以及计算图从哪里开始求梯度。",
      },
    ],
    practice: [
      {
        title: "Part 00 · 最小训练接口",
        href: "/00_Prerequisites/12_PyTorch_Minimal_Training_Interface.html",
        description: "练习跟踪预测、损失、反向和参数变化。",
      },
    ],
    completion: "一次前向记录能指出模型输出、有效预测目标和损失之间的关系。",
  },
  {
    number: 1,
    title: "注意力、位置与历史读取",
    goal: "注意力头组织决定历史 K/V 怎样表示，位置和可见范围决定当前查询可以读哪里。",
    reading: [
      {
        title: "架构演进 · 注意力表示",
        href: "/topic_discussion/llm_architecture_evolution/04_attention_evolution.html",
        description: "正文对照不同头共享方式与潜在表示，说明读取历史和缓存容量的变化。",
      },
      {
        title: "架构演进 · 位置与访问范围",
        href: "/topic_discussion/llm_architecture_evolution/05_rope_position_encoding.html",
        description: "正文区分位置信息如何进入注意力分数与窗口规则如何限制可见位置。",
      },
    ],
    practice: [
      {
        title: "Part 02 · MHA、MQA 与 GQA",
        href: "/02_PyTorch_Algorithms/04_Attention_MHA_GQA.html",
        description: "练习用张量形状核对查询头与 K/V 头的映射。",
      },
    ],
    completion: "一份前向对照能说明 K/V 头布局、位置编码和可见历史分别怎样改变计算。",
  },
  {
    number: 2,
    title: "前馈网络与稀疏专家",
    goal: "稠密前馈给每个词元使用同一组参数，混合专家给词元选择部分参数。",
    reading: [
      {
        title: "架构演进 · MLP 与前馈网络",
        href: "/topic_discussion/llm_architecture_evolution/07_mlp_ffn_evolution.html",
        description: "正文比较稠密前馈和门控通道怎样改变隐状态。",
      },
      {
        title: "架构演进 · MoE 与稀疏容量",
        href: "/topic_discussion/llm_architecture_evolution/09_moe_sparsity_evolution.html",
        description: "正文解释 token 怎样分给各个专家，专家收满时会发生什么，以及分配不均为何让部分设备等待。",
      },
    ],
    practice: [
      {
        title: "Part 02 · MoE 路由",
        href: "/02_PyTorch_Algorithms/06_MoE_Router.html",
        description: "练习记录词元选择了哪些专家以及分配如何影响负载。",
      },
    ],
    completion: "对照能说明每个词元实际经过哪些参数，以及路由和容量带来的代价。",
  },
  {
    number: 3,
    title: "递推状态与混合记忆",
    goal: "显式历史可以按位置检索，递推状态则把已有信息合在较紧凑的状态里。混合架构在不同层使用两种方式。",
    reading: [
      {
        title: "架构演进 · 线性注意力与混合记忆",
        href: "/topic_discussion/llm_architecture_evolution/10_linear_attention_ssm_and_hybrid.html",
        description: "正文比较显式检索、递推更新和混合层的分工。",
      },
    ],
    practice: [
      {
        title: "Part 02 · 线性注意力与递推状态",
        href: "/02_PyTorch_Algorithms/45_Linear_Attention_and_Recurrent_State.html",
        description: "练习对照全序列计算和按步累积状态的结果。",
      },
    ],
    completion: "对照能解释模型保存了什么状态、能直接读回什么历史，以及代价体现在哪里。",
  },
  {
    number: 4,
    title: "计算图与局部反向",
    goal: "梯度从损失沿着前向依赖传播。不同操作保存的中间量和分支梯度的汇合位置各不相同。",
    reading: [
      {
        title: "训练机制 · 自动求导与 Transformer 反向",
        href: "/topic_discussion/backpropagation_training_mechanism/02_autograd_and_transformer_backward.html",
        description: "正文从计算图走到注意力和残差，展示分支梯度怎样汇合。",
      },
    ],
    practice: [
      {
        title: "Part 02 · Attention 反向与自定义 Autograd",
        href: "/02_PyTorch_Algorithms/10_Attention_Backward_and_Custom_Autograd.html",
        description: "练习核对手写反向需要的前向状态，并与参考梯度比较。",
      },
    ],
    completion: "局部反向记录能指出上游梯度、保存状态及各参数的梯度来源。",
  },
  {
    number: 5,
    title: "损失归约、梯度累积与参数更新",
    goal: "不同微批次可能包含不同数量的有效目标。各批次的损失权重会影响合并后的梯度。",
    reading: [
      {
        title: "训练机制 · 损失归约与有效更新",
        href: "/topic_discussion/backpropagation_training_mechanism/03_loss_reduction_gradient_accumulation_effective_update.html",
        description: "正文比较按批次平均和按有效目标加权，并解释精度跳步怎样影响优化器。",
      },
    ],
    practice: [
      {
        title: "Part 02 · 梯度累积",
        href: "/02_PyTorch_Algorithms/11_Gradient_Accumulation.html",
        description: "练习用整批和拆分微批次比较梯度与参数变化。",
      },
    ],
    completion: "对照记录包含有效目标数、损失归约、累积梯度以及实际更新次数。",
  },
  {
    number: 6,
    title: "训练状态、重算与卸载",
    goal: "少保存的激活可在反向时重算，卸载的状态则需要重新搬回。两种办法用不同开销换显存。",
    reading: [
      {
        title: "训练机制 · 激活检查点与卸载",
        href: "/topic_discussion/backpropagation_training_mechanism/05_checkpointing_and_offload.html",
        description: "正文比较重算、数据搬运和被保留的训练状态。",
      },
    ],
    practice: [
      {
        title: "Part 02 · 检查点与卸载基准",
        href: "/02_PyTorch_Algorithms/76_Activation_Checkpoint_Offload_Benchmark.html",
        description: "项目在固定模型和输入下对比两种策略的正确性、峰值显存与时间。",
      },
    ],
    completion: "比较记录同时说明输出或梯度一致性、显存峰值和训练步耗时。",
  },
]
