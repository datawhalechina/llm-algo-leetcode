import type { TopicTask } from './topic-task-data'

export const dataEngineeringTasks: readonly TopicTask[] = [
  {
    number: 0,
    title: "数据用途与评测目标",
    goal: "区分训练、检索和独立评测需要的数据，并定义要观察的模型行为。",
    reading: [
      {
        title: "数据生命周期与使用约定",
        href: "/topic_discussion/data_engineering/00_data_lifecycle_and_contract.html",
        description: "正文说明原始记录怎样处理成训练样本、检索资料或测试题。",
      },
      {
        title: "评测目标与评分",
        href: "/topic_discussion/data_engineering/09_model_evaluation_metrics_and_scoring.html",
        description: "正文比较不同任务用什么作输入、模型应输出什么，以及怎样给答案打分。",
      },
    ],
    practice: [
      {
        title: "配置与数据入口",
        href: "/00_Prerequisites/04_Python_Config_and_Data_Entry.html",
        description: "Notebook 展示把文件路径、读写规则和可重复配置放进同一实验。",
      },
    ],
    completion: "能说明一批数据服务于什么用途、包含哪些字段，以及评测希望证明什么。",
  },
  {
    number: 1,
    title: "采集、解析与来源",
    goal: "理解如何把异构文件转换成统一记录，同时保留来源、解析失败和版本信息。",
    reading: [
      {
        title: "采集、解析与来源记录",
        href: "/topic_discussion/data_engineering/01_collection_parsing_contract.html",
        description: "正文约定来源、字段与失败状态的记录方式。",
      },
    ],
    practice: [
      {
        title: "数据读写与配置",
        href: "/00_Prerequisites/04_Python_Config_and_Data_Entry.html",
        description: "Notebook 用读写和配置示例展示输入位置及处理条件如何记录。",
      },
    ],
    completion: "能用一条正常记录和一条失败记录解释数据从哪里来、如何被解析。",
  },
  {
    number: 2,
    title: "清洗、去重与评测隔离",
    goal: "明确清洗、近重复处理和训练评测隔离各自解决的问题。",
    reading: [
      {
        title: "质量检查与评测隔离",
        href: "/topic_discussion/data_engineering/02_cleaning_quality_chain.html",
        description: "正文沿处理顺序展示每次清洗怎样改变可用样本及评测可信度。",
      },
    ],
    practice: [
      {
        title: "检查 SFT 样本",
        href: "/02_PyTorch_Algorithms/32_Data_Engineering_for_SFT.html",
        description: "Notebook 展示样本字段、模板和标签的质量检查。",
      },
      {
        title: "SFT 数据质量项目",
        href: "/02_PyTorch_Algorithms/64_SFT_Data_Quality_Project.html",
        description: "Notebook 把过滤规则与后续训练验证连起来。",
      },
    ],
    completion: "能区分质量问题、重复内容与数据泄漏，并列出过滤前后的样本变化。",
  },
  {
    number: 3,
    title: "数据混合与长度组织",
    goal: "理解任务比例、总词元和样本长度怎样影响训练曝光量与有效计算。",
    reading: [
      {
        title: "采样和混合策略",
        href: "/topic_discussion/data_engineering/03_data_mixture_and_curriculum.html",
        description: "正文解释数据分布、顺序与长度组织怎样改变训练输入。",
      },
    ],
    practice: [
      {
        title: "长上下文微调",
        href: "/02_PyTorch_Algorithms/30_Long_Context_Fine_Tuning.html",
        description: "Notebook 展示长短样本、打包与截断对训练输入的影响。",
      },
      {
        title: "继续预训练与能力保留",
        href: "/02_PyTorch_Algorithms/56_Continual_Pretraining_and_Retention.html",
        description: "Notebook 用对照实验观察数据变化后的能力保留。",
      },
    ],
    completion: "能说清一个混合比例按样本还是按词元统计，并记录截断或打包后保留的内容。",
  },
  {
    number: 4,
    title: "示范、合成与轨迹验证",
    goal: "比较人工示范、生成样本和工具交互记录各自需要通过哪些检查。",
    reading: [
      {
        title: "合成数据与轨迹验证",
        href: "/topic_discussion/data_engineering/04_synthetic_data_and_trajectory_validation.html",
        description: "正文说明候选生成、实际执行、验证与保留的关系。",
      },
    ],
    practice: [
      {
        title: "生成样本与自动检查",
        href: "/02_PyTorch_Algorithms/PT-SYNTHETIC-DATA_Instruction_Generation_and_Verifier_Admission.html",
        description: "Notebook 展示如何给生成候选配对可核对的验证结果。",
      },
      {
        title: "环境轨迹与奖励归因",
        href: "/02_PyTorch_Algorithms/PT-AGENTIC-RL_Environment_Trajectory_and_Credit_Assignment.html",
        description: "Notebook 展示交互记录、环境反馈和最终奖励的对应关系。",
      },
    ],
    completion: "能解释哪个可检查的信号支持保留一条样本，以及失败信息如何被记录。",
  },
  {
    number: 5,
    title: "训练、检索与评测的输入",
    goal: "按用途区分后训练样本、检索索引和评测工作负载各自需要的字段与版本。",
    reading: [
      {
        title: "后训练数据接口",
        href: "/topic_discussion/data_engineering/05_post_training_data_interfaces.html#输入准备好后-怎样进入所选任务",
        description: "这一节从训练、检索和评测三个入口说明数据准备完成后的去向。",
      },
    ],
    practice: [
      {
        title: "SFT 标签与损失",
        href: "/02_PyTorch_Algorithms/13_SFT_Training_Loop.html",
        description: "Notebook 展开训练分支里模板化文本、词元、标签和损失的关系。",
      },
    ],
    optional: [
      {
        title: "检索切块与索引",
        href: "/topic_discussion/data_engineering/07_retrieval_chunks_and_index_updates.html",
        description: "正文说明文档切成片段后怎样保留来源、何时更新索引，以及检索时用什么作为输入。",
      },
      {
        title: "评测负载与校准",
        href: "/topic_discussion/data_engineering/08_evaluation_workloads_and_calibration.html",
        description: "正文说明样本组成、运行设置和评分校准怎样影响结果。",
      },
      {
        title: "模型评测与评分",
        href: "/topic_discussion/data_engineering/09_model_evaluation_metrics_and_scoring.html",
        description: "正文解释指标的适用任务和人工、自动评分的差异。",
      },
    ],
    completion: "能举一个训练、检索或评测的例子，说明用了哪批样本、处理后生成了什么，以及最后得到什么结果。",
  },
  {
    number: 6,
    title: "版本变更与回归验证",
    goal: "本节用同一组题目和评分规则比较改动前后的结果，并记录所用的数据和模型版本。",
    reading: [
      {
        title: "成对比较与能力回归",
        href: "/topic_discussion/data_engineering/10_baseline_comparison_and_regression.html",
        description: "正文强调同一批样本、固定条件与失败案例的成对比较。",
      },
      {
        title: "流水线血缘和下游验证",
        href: "/topic_discussion/data_engineering/06_pipeline_lineage_and_downstream_validation.html",
        description: "正文说明版本引用、变化范围和恢复条件怎样一起记录。",
      },
    ],
    practice: [
      {
        title: "偏好数据与评测",
        href: "/02_PyTorch_Algorithms/50_Preference_Data_and_Evaluation.html",
        description: "Notebook 用成对数据展示如何组织和比较评测结果。",
      },
    ],
    completion: "能解释一项变化为何保留、回退或需要复测，并定位所用数据版本。",
  },
]
