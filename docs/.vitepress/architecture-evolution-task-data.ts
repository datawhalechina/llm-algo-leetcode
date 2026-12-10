import type { TopicTask } from './topic-task-data'

export const architectureEvolutionTasks: readonly TopicTask[] = [
  {
    number: 0,
    title: '解码器与架构基线',
    goal: '三篇正文沿同一次解码器前向展开，解释词元编号怎样一步步变成下一词元的预测。',
    reading: [
      {
        title: '01 · 仅解码器主干',
        href: '/topic_discussion/llm_architecture_evolution/01_transformer_decoder.html',
        description: '从整体看解码器的输入、各层隐状态和最后给出的词表分数。',
      },
      {
        title: '02 · 分词与输入表示',
        href: '/topic_discussion/llm_architecture_evolution/02_tokenization_embedding.html',
        description: '回到前向的输入端，解释分词、词元编号和嵌入向量怎样接在一起。',
      },
      {
        title: '06 · Transformer 块与残差',
        href: '/topic_discussion/llm_architecture_evolution/06_block_residual_path.html',
        description: '放大到一个 Transformer 块，分别看注意力和前馈网络产生的结果怎样加回隐状态。',
      },
    ],
    practice: [{
      title: 'Part 02 · LLaMA3 Block',
      href: '/02_PyTorch_Algorithms/05_LLaMA3_Block_Tutorial.html',
      description: 'Notebook 把注意力、前馈网络和残差放进同一个 Block，展示每部分的输入输出怎样衔接。',
    }],
    completion: '一次完整的前向记录能把词元嵌入、注意力、前馈网络和两次残差更新连起来。',
  },
  {
    number: 1,
    title: "注意力表示与 KV 压缩",
    goal: "多个查询头可以共享 K/V，历史状态也可以使用更紧凑的表示。两种选择都会改变解码读取的数据。",
    reading: [
      {
        title: "注意力表示演进",
        href: "/topic_discussion/llm_architecture_evolution/04_attention_evolution.html",
        description: "正文从多头注意力讲到头共享和潜在表示，比较状态大小与恢复方式。",
      },
    ],
    practice: [
      {
        title: "Part 02 · MHA、MQA 与 GQA",
        href: "/02_PyTorch_Algorithms/04_Attention_MHA_GQA.html",
        description: "练习用张量形状跟踪查询头与 K/V 头如何配对。",
      },
      {
        title: "Part 02 · MLA 与 KV 结构基准",
        href: "/02_PyTorch_Algorithms/71_MLA_KV_Cache_Architecture_Benchmark.html",
        description: "基准对比几种历史状态表示在各自执行条件下的容量和耗时。",
      },
    ],
    completion: "对照能说明查询头的映射、每个词元保存的状态以及推理解码的读写变化。",
  },
  {
    number: 2,
    title: "归一化与前馈网络",
    goal: "Transformer 块里，归一化负责数值尺度，前馈网络通过通道变换和门控改变每个词元的表示。",
    reading: [
      {
        title: "归一化演进",
        href: "/topic_discussion/llm_architecture_evolution/03_norm_evolution.html",
        description: "正文对比 LayerNorm 和 RMSNorm，说明归一化的位置怎样影响残差流。",
      },
      {
        title: "MLP 与前馈网络",
        href: "/topic_discussion/llm_architecture_evolution/07_mlp_ffn_evolution.html",
        description: "正文比较基础前馈与门控前馈的通道、参数与计算。",
      },
    ],
    practice: [
      {
        title: "Part 02 · RMSNorm",
        href: "/02_PyTorch_Algorithms/01_RMSNorm_Tutorial.html",
        description: "练习观察输入尺度、均方根和可学习缩放。",
      },
      {
        title: "Part 02 · SwiGLU",
        href: "/02_PyTorch_Algorithms/02_SwiGLU_Activation.html",
        description: "练习拆开展开、门控和投影，核对中间形状。",
      },
    ],
    completion: "读完可以说明归一化位置与门控前馈的职责，并核对相同配置下的参数和形状。",
  },
  {
    number: 3,
    title: "位置、访问范围与长上下文",
    goal: "位置编码让注意力区分相对位置，访问规则决定能读哪些历史。两者对长上下文的影响不同。",
    reading: [
      {
        title: "RoPE 与长上下文",
        href: "/topic_discussion/llm_architecture_evolution/05_rope_position_encoding.html",
        description: "正文用旋转位置和注意力窗口说明位置与访问范围的区别。",
      },
    ],
    practice: [
      {
        title: "Part 02 · 旋转位置编码",
        href: "/02_PyTorch_Algorithms/03_RoPE_Tutorial.html",
        description: "练习对照旋转前后的查询与键。",
      },
      {
        title: "Part 02 · 局部、滑动窗口与稀疏注意力",
        href: "/02_PyTorch_Algorithms/44_Local_Sliding_and_Sparse_Attention.html",
        description: "练习用掩码与输入范围比较几种历史访问方式。",
      },
    ],
    completion: "比较结果能标出可读历史范围，并解释位置变化或窗口限制怎样影响结果与开销。",
  },
  {
    number: 4,
    title: "MoE 与稀疏容量",
    goal: "专家模型用多个前馈子网络扩大总参数量，每个词元只运行路由选中的部分。",
    reading: [
      {
        title: "MoE 与稀疏容量",
        href: "/topic_discussion/llm_architecture_evolution/09_moe_sparsity_evolution.html",
        description: "正文把总参数、激活参数、负载和通信代价放在一起对照。",
      },
    ],
    practice: [
      {
        title: "Part 02 · MoE 路由",
        href: "/02_PyTorch_Algorithms/06_MoE_Router.html",
        description: "练习跟踪词元怎样被分发到专家并合并回来。",
      },
      {
        title: "Part 02 · 负载均衡损失",
        href: "/02_PyTorch_Algorithms/07_MoE_Load_Balancing_Loss.html",
        description: "练习对照不同路由分布怎样影响专家负载。",
      },
    ],
    completion: "路由记录包含专家选择、每个专家的负载和容量不足时的处理方式。",
  },
  {
    number: 5,
    title: "递推状态与混合记忆",
    goal: "递推结构逐步更新一个状态，显式注意力则保留历史条目供读取。混合模型可以让两种结构各管一部分层。",
    reading: [
      {
        title: "线性注意力、SSM 与混合记忆",
        href: "/topic_discussion/llm_architecture_evolution/10_linear_attention_ssm_and_hybrid.html",
        description: "正文区分递推状态的更新、显式检索和混合层的职责。",
      },
    ],
    practice: [
      {
        title: "Part 02 · 线性注意力与递推状态",
        href: "/02_PyTorch_Algorithms/45_Linear_Attention_and_Recurrent_State.html",
        description: "练习对照全序列与逐步更新的计算结果。",
      },
      {
        title: "Part 02 · 混合记忆架构",
        href: "/02_PyTorch_Algorithms/ARCH-HYBRID-MEMORY_Attention_SSM_Hybrid.html",
        description: "练习比较同一模型里递推层和注意力层持有的状态。",
      },
    ],
    completion: "一份对照能说明两种表示分别保存哪些信息，以及更新和访问的不同成本。",
  },
  {
    number: 6,
    title: "核对并比较模型架构",
    goal: "同一家族的两个模型可能用了不同的注意力或专家。配置写了什么，可以用代码里的模块和权重形状核对。",
    reading: [
      {
        title: "代表模型的结构对比",
        href: "/topic_discussion/llm_architecture_evolution/08_representative_models.html",
        description: "正文用注意力头和前馈网络举例，说明配置字段怎样对应到实际模块。",
      },
    ],
    practice: [
      {
        title: "Part 02 · 模型架构探索",
        href: "/02_PyTorch_Algorithms/61_Model_Architecture_Exploration.html",
        description: "Notebook 读取几个代表模型的配置和子模块，把实际使用的注意力和前馈结构放在一起比较。",
      },
    ],
    completion: "能从配置和代码里核对一项结构，比如 KV 头数，并说清比较的是哪个模型版本、什么输入长度下看到的差异。",
  },
]
