import type { TopicTask } from './topic-task-data'

const topic = '/topic_discussion/post_training_optimization/'
const part02 = '/02_PyTorch_Algorithms/'

export const postTrainingTasks: readonly TopicTask[] = [
  {
    number: 0,
    title: '目标诊断与阶段准入',
    goal: '同样是回答出错，改提示、补外部信息、接工具和更新参数解决的是不同问题。这里从一组可复现的失败出发比较这些方法。',
    reading: [{
      title: '问题链 · 先判断是否需要改变模型参数',
      href: topic + 'walkthrough.html#stage-selection',
      description: '同一例子区分答错和格式出错，展示如何用提示、计算工具和检索复测已有模型。',
    }],
    practice: [{
      title: 'Part 02 · 后训练准入练习',
      href: part02 + '33_Fine_Tuning_Readiness.html',
      description: '练习用失败记录、示范和评测条件比较不同干预，说明哪些情况已有模型足以解决。',
    }],
    choices: [
      {
        title: '已有方案满足要求 · 独立评测',
        href: topic + '10_evaluation_and_adoption_decision.html',
        description: '用于提示、检索或工具已经解决目标问题的情况，评测核对收益、能力保持和资源条件。',
      },
      {
        title: '有参考答案或示范 · SFT 数据',
        href: topic + '01_sft_data_and_loss.html',
        description: '用于模型仍需要学习任务行为的情况，正文解释示范中的哪些词元参与监督。',
      },
      {
        title: '已有可比较的回答 · 离线偏好',
        href: topic + '05_dpo_and_preference_optimization.html',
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
    completion: '诊断记录能对应上失败现象、已有反馈和选择的改进方法，并保留用于复测的条件。',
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
    next: {
      title: '下一步 · 轨迹生命周期',
      href: topic + '08_trajectory_lifecycle_and_environment_interaction.html',
    },
  },
]
