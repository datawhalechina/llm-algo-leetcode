import type { DefaultTheme } from 'vitepress/theme'

const architecturePath = '/topic_discussion/llm_architecture_evolution/'

const topicTask = (number: number, text: string) =>
  `<span class="topic-task-label"><span class="topic-task-number">Task ${number} ·</span> ${text}</span>`

type Lesson = readonly [title: string, page: string]
type Task = readonly [title: string, pages: string | readonly Lesson[]]

function taskSidebar(
  folder: string,
  title: string,
  tasks: readonly Task[],
  resources: readonly Lesson[],
): DefaultTheme.SidebarItem[] {
  const base = '/topic_discussion/' + folder + '/'
  const lesson = (text: string, page: string): DefaultTheme.SidebarItem => ({
    text,
    link: page.startsWith('/') ? page : base + page,
  })

  return [{
    text: `<span class="topic-sidebar-title">${title}</span>`,
    items: [
      { text: '学习首页', link: '/learn/' + folder.replaceAll('_', '-') },
      lesson('完整专题导读', 'intro'),
      ...tasks.map(([label, pages], number) => {
        const text = topicTask(number, label)
        return typeof pages === 'string'
          ? lesson(text, pages)
          : { text, collapsed: true, items: pages.map(([name, page]) => lesson(name, page)) }
      }),
      {
        text: '参考资料',
        collapsed: true,
        items: resources.map(([name, page]) => lesson(name, page)),
      },
    ],
  }]
}

const labResources: readonly Lesson[] = [
  ['问题链与图册', 'walkthrough'],
  ['判断手册', 'casebook'],
  ['术语表', 'glossary'],
  ['公式索引', 'formula_reference'],
  ['实验环境与预检', 'quickstart'],
  ['实验资产表', 'experiment_assets'],
]

const trainingMechanism = '/topic_discussion/backpropagation_training_mechanism/'

export const scopedTopicSidebars: DefaultTheme.SidebarMulti = {
  [architecturePath]: taskSidebar(
    'llm_architecture_evolution',
    '模型架构演进',
    [
      ['解码器与架构基线', [
        ['仅解码器主干', '01_transformer_decoder'],
        ['分词与输入表示', '02_tokenization_embedding'],
        ['Transformer 块与残差', '06_block_residual_path'],
      ]],
      ['注意力与 KV 表示', '04_attention_evolution'],
      ['归一化与前馈网络', [
        ['归一化演进', '03_norm_evolution'],
        ['MLP / FFN 演进', '07_mlp_ffn_evolution'],
      ]],
      ['位置与长上下文', '05_rope_position_encoding'],
      ['MoE 与稀疏容量', '09_moe_sparsity_evolution'],
      ['SSM 与混合记忆', '10_linear_attention_ssm_and_hybrid'],
      ['架构审计与选型', '08_representative_models'],
    ],
    [
      ['架构演进问题链', 'walkthrough'],
      ['问题排查手册', 'casebook'],
      ['术语表', 'glossary'],
      ['实验环境与预检', 'quickstart'],
      ['实验资产表', 'experiment_assets'],
    ],
  ),
  '/topic_discussion/model_architecture_and_training/': taskSidebar(
    'model_architecture_and_training',
    '模型架构与训练',
    [
      ['解码器与训练起点', architecturePath + '01_transformer_decoder'],
      ['注意力、位置与历史读取', architecturePath + '04_attention_evolution'],
      ['前馈网络与稀疏专家', architecturePath + '07_mlp_ffn_evolution'],
      ['SSM 与混合记忆', architecturePath + '10_linear_attention_ssm_and_hybrid'],
      ['计算图与局部反向', trainingMechanism + '02_autograd_and_transformer_backward'],
      ['梯度累积与有效更新', trainingMechanism + '03_loss_reduction_gradient_accumulation_effective_update'],
      ['训练状态与重算卸载', trainingMechanism + '05_checkpointing_and_offload'],
    ],
    [
      ['从模型结构到一次训练更新', 'walkthrough'],
      ['模型架构演进', '/learn/llm-architecture-evolution'],
      ['反向传播与训练机制', '/learn/backpropagation-training-mechanism'],
    ],
  ),
  '/topic_discussion/post_training_optimization/': taskSidebar(
    'post_training_optimization',
    '后训练优化',
    [
      ['目标诊断与阶段准入', '04_end_to_end_experiment'],
      ['数据准备与监督目标', '01_sft_data_and_loss'],
      ['更新范围与高效适配', [
        ['LoRA、PEFT 与训练对象', '02_lora_peft_design'],
        ['训练控制与低资源 SFT', '03_training_control'],
      ]],
      ['偏好数据与离线优化', '05_dpo_and_preference_optimization'],
      ['奖励与在线策略更新', [
        ['奖励信号、PPO 与 RLHF', '06_rlhf_and_ppo_system_cost'],
        ['GRPO、RLOO 与组内奖励', '07_grpo_and_groupwise_alignment'],
      ]],
      ['轨迹、执行与恢复', [
        ['轨迹生命周期与环境交互', '08_trajectory_lifecycle_and_environment_interaction'],
        ['在线训练交付与执行系统', '09_rl_execution_system_and_efficiency'],
      ]],
      ['独立评测与采用决策', '10_evaluation_and_adoption_decision'],
    ],
    labResources,
  ),
  '/topic_discussion/performance_optimization/': taskSidebar(
    'performance_optimization',
    '性能优化',
    [
      ['明确问题并建立基线', '01_performance_problem_and_benchmark'],
      ['定位耗时、等待与显存峰值', [
        ['时间线、I/O 与关键路径', 'methods/03_time_breakdown_and_trace_reading'],
        ['显存时间线与驻留状态', 'methods/04_memory_timeline_and_residency'],
      ]],
      ['判断限制并选择改动', [
        ['资源约束与候选代价', '02_observability_and_profiling'],
        ['计算、通信与 I/O', '05_compute_communication_and_io'],
      ]],
      ['改善训练步骤与状态开销', '03_training_memory_ledger'],
      ['改善推理延迟、吞吐与容量', '04_inference_memory_and_kv_cache'],
      ['核对执行并验证单项收益', '06_cost_model_and_production_decision'],
      ['组合策略并复查瓶颈', '07_end_to_end_performance_engineering'],
    ],
    [
      ['测量与诊断方法索引', 'methods/intro'],
      ['测量对象与边界', 'methods/01_why_profiling_matters'],
      ['可重复基线', 'methods/02_reproducible_baseline'],
      ['瓶颈归因', 'methods/05_bottleneck_attribution'],
      ['基准设计与回归验证', 'methods/06_benchmark_design_and_regression_validation'],
      ['从归因到行动', 'methods/07_diagnosis_and_action_decision'],
      ...labResources,
      ['GPU 实验预检', 'gpu_quickstart'],
      ['测量资产表', 'measurement_assets'],
    ],
  ),
  '/topic_discussion/operator_optimization/': taskSidebar(
    'operator_optimization',
    '算子优化',
    [
      ['优化对象与比较基线', '01_optimization_targets_and_baselines'],
      ['图编译、融合与准备成本', '02_graph_compilation_and_fusion'],
      ['布局、逐元素融合与归约', '03_kernel_semantics_and_memory'],
      ['矩阵分块与 Attention', '04_attention_and_inference_data_paths'],
      ['编译产物、资源与调优', '05_measurement_profiling_and_autotuning'],
      ['传输、提交与显存生命周期', '06_cuda_execution_and_runtime_constraints'],
      ['接口、组件与负载复测', '07_integration_benchmarking_and_adoption'],
    ],
    labResources,
  ),
}
