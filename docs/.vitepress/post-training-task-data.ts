import type { TopicTask } from './topic-task-data'

const topic = '/topic_discussion/post_training_optimization/'
const part02 = '/02_PyTorch_Algorithms/'

export const postTrainingTasks: readonly TopicTask[] = [
  {
    number: 0,
    title: '判断是否需要后训练',
    goal: '同样是回答出错，改提示、补外部信息、接工具和更新参数解决的是不同问题。这里从一组可复现的失败出发比较这些方法。',
    reading: [{
      title: '问题链 · 先判断是否需要改变模型参数',
      href: topic + 'walkthrough.html#stage-selection',
      description: '同一例子区分答错和格式出错，展示如何用提示、计算工具和检索复测已有模型。',
    }],
    practice: [{
      title: 'Part 02 · 判断是否需要微调',
      href: part02 + '33_Fine_Tuning_Readiness.html',
      description: '练习用失败记录、示范和评测条件比较不同干预，说明哪些情况已有模型足以解决。',
    }],
    choices: [
      {
        title: '已有方案满足要求 · 独立评测',
        href: '/learn/post-training-optimization/task-6.html',
        description: '用于提示、检索或工具已经解决目标问题的情况，评测核对收益、能力保持和资源条件。',
      },
      {
        title: '有参考答案或示范 · SFT 数据',
        href: '/learn/post-training-optimization/task-1.html',
        description: '用于模型仍需要学习任务行为的情况，正文解释示范中的哪些词元参与监督。',
      },
      {
        title: '已有可比较的回答 · 离线偏好',
        href: '/learn/post-training-optimization/task-3.html',
        description: '用于已经积累成对偏好或可靠正负标签的情况，正文比较 DPO 和 KTO 如何使用这些反馈。',
      },
      {
        title: '需要模型尝试新答案 · 奖励与在线更新',
        href: '/learn/post-training-optimization/task-4.html',
        description: '用于已有可区分结果好坏的评分规则、并希望比较当前模型新回答的情况。',
      },
    ],
    optional: [{
      title: '04 · SFT 基线与升级条件',
      href: topic + '04_end_to_end_experiment.html#sft-upgrade-conditions',
      description: '针对已经有监督微调基线的情况，解释何时继续补示范、何时考虑其他反馈。',
    }],
    completion: '能用一个答错的例子，说明手头有哪些参考答案或反馈，为什么改提示、补检索或微调，并用同一组输入复测。',
  },
  {
    number: 1,
    title: "数据准备与监督目标",
    goal: "监督微调的信号来自示范回答中被标出的词元。数据去重、模板和截断都会改变这部分信号。",
    reading: [
      {
        title: "SFT 数据与监督位置",
        href: "/topic_discussion/post_training_optimization/01_sft_data_and_loss.html",
        description: "这一章把对话模板、标签掩码和损失分母放在同一个例子里。",
      },
    ],
    practice: [
      {
        title: "Part 02 · 检查数据格式与评测泄漏",
        href: "/02_PyTorch_Algorithms/32_Data_Engineering_for_SFT.html",
        description: "练习检查样本来源、切分和训练评测之间的重合。",
      },
      {
        title: "Part 02 · SFT 训练循环",
        href: "/02_PyTorch_Algorithms/13_SFT_Training_Loop.html",
        description: "同一批对话被转换成标签，练习展示哪些回答位置实际参与损失。",
      },
    ],
    completion: "一份样本核对记录包含训练与评测切分、有效监督词元和截断后留下的目标。",
  },
  {
    number: 2,
    title: "参数适配与训练控制",
    goal: "LoRA 的更新范围、秩和显存预算决定了训练对象，训练控制决定一次参数更新怎样实际发生。",
    reading: [
      {
        title: "LoRA 与训练对象",
        href: "/topic_discussion/post_training_optimization/02_lora_peft_design.html",
        description: "正文比较基座和低秩分支，解释模块范围、秩和缩放的作用。",
      },
      {
        title: "训练控制",
        href: "/topic_discussion/post_training_optimization/03_training_control.html",
        description: "这一章解释多个微批次怎样形成一次更新，以及何时发生数值跳步。",
      },
    ],
    practice: [
      {
        title: "Part 02 · LoRA 基础",
        href: "/02_PyTorch_Algorithms/14_LoRA_Tutorial.html",
        description: "练习把低秩分支接到线性层，核对可训练参数和重载结果。",
      },
      {
        title: "Part 02 · SFT 有效更新与训练闭环",
        href: "/02_PyTorch_Algorithms/15_End_to_End_Fine_Tuning_Experiment.html",
        description: "练习把监督目标和参数更新放进一个可复查的训练循环。",
      },
    ],
    completion: "适配记录能说明更新了哪些参数、一次更新包含多少有效词元，以及保存后怎样重载。",
  },
  {
    number: 3,
    title: "偏好数据与离线优化",
    goal: "离线偏好训练使用已有的回答反馈。成对偏好和单条正负标签提供的信号不同。",
    reading: [
      {
        title: "DPO、KTO 与离线反馈",
        href: "/topic_discussion/post_training_optimization/05_dpo_and_preference_optimization.html",
        description: "正文比较成对偏好和二元反馈，说明参考策略与正则约束怎样影响更新。",
      },
    ],
    practice: [
      {
        title: "Part 02 · 偏好数据与评测",
        href: "/02_PyTorch_Algorithms/50_Preference_Data_and_Evaluation.html",
        description: "练习把训练偏好对和独立评测分开，核对回答与标签对应。",
      },
      {
        title: "Part 02 · 离线 DPO 项目",
        href: "/02_PyTorch_Algorithms/84_DPO_Preference_Project.html",
        description: "固定偏好对和参考策略后，项目对照更新前后的留出评分与资源开销。",
      },
    ],
    completion: "一份离线对照能解释反馈形式、训练目标和独立回答评测分别说明什么。",
  },
  {
    number: 4,
    title: '奖励与在线策略更新',
    goal: '模型生成新样本后，奖励说明结果表现，优势用于衡量相对基线的好坏。不同的基线会改变更新信号。',
    reading: [
      {
        title: '06 · 奖励信号与 PPO',
        href: topic + '06_rlhf_and_ppo_system_cost.html',
        description: '这一篇区分奖励、价值和优势，说明 PPO 怎样从当前策略的采样结果构造更新。',
      },
      {
        title: '07 · 组内奖励与 GRPO',
        href: topic + '07_grpo_and_groupwise_alignment.html',
        description: '这一篇用同一道题的多个回答比较组内基线，解释奖励同分时为什么可能失去可用的更新信号。',
      },
    ],
    practice: [
      {
        title: 'Part 02 · 奖励、价值与优势',
        href: part02 + 'PT-REWARD-SIGNAL_Reward_Model_Value_and_Advantage.html',
        description: '练习对照同一组样本的奖励、价值估计和优势，展示三者各在训练的哪个位置使用。',
      },
      {
        title: 'Part 02 · 在线奖励优化项目',
        href: part02 + '85_GRPO_Groupwise_Alignment_Project.html',
        description: '项目把可验证评分、组内更新和留出任务复测连起来，用于观察奖励提升是否同时改善独立结果。',
      },
    ],
    optional: [{
      title: '04 · 在线训练试跑检查',
      href: topic + '04_end_to_end_experiment.html#online-update-readiness',
      description: '涉及真实训练时，这一节列出评分和一次更新需要核对的条件。',
    }],
    completion: '一组样本的记录能对应回答、奖励、所用基线和更新信号，并区分训练奖励与独立评测结果。',
  },
  {
    number: 5,
    title: "轨迹、执行与恢复",
    goal: "多轮交互会留下动作、工具反馈、评分和策略版本。每个阶段都需要知道哪些记录仍可用于更新。",
    reading: [
      {
        title: "轨迹生命周期与环境交互",
        href: "/topic_discussion/post_training_optimization/08_trajectory_lifecycle_and_environment_interaction.html",
        description: "正文追踪生成、评分、消费和提交的状态变化，并解释失败重试。",
      },
      {
        title: "在线训练与执行系统",
        href: "/topic_discussion/post_training_optimization/09_rl_execution_system_and_efficiency.html",
        description: "这一章把采样、奖励和训练放到队列与资源共享中，展示等待与恢复发生在哪里。",
      },
    ],
    practice: [
      {
        title: "Part 02 · 生命周期与恢复",
        href: "/02_PyTorch_Algorithms/86_DPO_Online_Benchmark.html",
        description: "项目以候选和基线的状态清单为例，区分继续、回退与重新采样的条件。",
      },
    ],
    completion: "轨迹记录能串起采样版本、评分、消费状态和失败后的恢复点。",
  },
  {
    number: 6,
    title: "用独立评测比较方案",
    goal: "平均分提高时，有些题仍可能比原来答得差。这里用同一套题目比较不同能力的表现，也记录各方案需要的时间和显存。",
    reading: [
      {
        title: "用独立评测比较方案",
        href: "/topic_discussion/post_training_optimization/10_evaluation_and_adoption_decision.html",
        description: "正文用同一任务和评分方法比较基线与候选，说明为什么总分不能替代失败切片。",
      },
    ],
    practice: [
      {
        title: "Part 02 · 独立评测练习",
        href: "/02_PyTorch_Algorithms/50_Preference_Data_and_Evaluation.html",
        description: "练习核对评测集合、配置和样本边际，区分训练指标与独立结果。",
      },
    ],
    optional: [
      {
        title: "Part 05 · MiniMind 后训练项目",
        href: "/05_Integrated_Projects_and_Decisions/02_Post_Training_Delivery/index.html",
        description: "项目从固定基座和本地数据出发，提供端到端训练、评测与对照。",
      },
    ],
    completion: "能用同一套题目找出哪些能力进步、哪些退步，并用具体错例说明为什么保留改动或切回原来的方法。",
  },
]
