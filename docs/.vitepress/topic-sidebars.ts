import type { DefaultTheme } from 'vitepress/theme'

const architecturePath = '/topic_discussion/llm_architecture_evolution/'

const topicTask = (number: number | string, text: string) =>
  `<span class="topic-task-label"><span class="topic-task-number">Task ${number} ·</span> ${text}</span>`

type Lesson = readonly [title: string, page: string]
type Task = readonly [title: string, pages: string | readonly Lesson[], number?: number | string]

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
      ...tasks.map(([label, pages, number], index) => {
        const text = topicTask(number ?? index, label)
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
  '/topic_discussion/inference_optimization/': [{
    text: '推理优化',
    items: [
      { text: '学习首页', link: '/learn/inference-optimization' },
      { text: '完整专题导读', link: '/topic_discussion/inference_optimization/intro' },
      { text: '01. 请求链路与指标', link: '/topic_discussion/inference_optimization/01_request_path_and_metrics' },
      { text: '02. 模型前向与计算执行', link: '/topic_discussion/inference_optimization/02_prefill_and_attention_kernel' },
      { text: '03. 解码策略', link: '/topic_discussion/inference_optimization/03_decoding_strategies' },
      { text: '04. KV Cache 表示、管理与复用', link: '/topic_discussion/inference_optimization/04_kv_cache_lifecycle_and_reuse' },
      { text: '05. 服务预算、连续批处理与阶段调度', link: '/topic_discussion/inference_optimization/05_serving_scheduling_and_pd' },
      { text: '06. 量化推理与部署', link: '/topic_discussion/inference_optimization/06_quantized_inference_and_deployment' },
      { text: '07. 端到端基准与决策', link: '/topic_discussion/inference_optimization/07_benchmark_and_decision' },
      { text: '08. 分布式推理与并行扩展', link: '/topic_discussion/inference_optimization/08_distributed_inference_and_parallelism' },
      {
        text: '教学引擎实践',
        collapsed: true,
        items: [
          { text: 'nano-vLLM 请求跟踪', link: '/topic_discussion/inference_optimization/nano_vllm_request_walkthrough' },
          { text: 'Mini-SGLang 缓存与执行', link: '/topic_discussion/inference_optimization/mini_sglang_cache_scheduling' }
        ]
      },
      {
        text: '参考资料',
        collapsed: true,
        items: [
          { text: '问题链与图册', link: '/topic_discussion/inference_optimization/walkthrough' },
          { text: '判断手册', link: '/topic_discussion/inference_optimization/casebook' },
          { text: '术语表', link: '/topic_discussion/inference_optimization/glossary' },
          { text: '实验环境与预检', link: '/topic_discussion/inference_optimization/quickstart' },
          { text: '实验资产', link: '/topic_discussion/inference_optimization/experiment_assets' }
        ]
      }
    ],
  }],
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
  [trainingMechanism]: taskSidebar(
    'backpropagation_training_mechanism',
    '反向传播与训练机制',
    [
      ['训练闭环与梯度信号', '01_training_loop_and_computation_graph'],
      ['计算图与局部反向', '02_autograd_and_transformer_backward', '1–2'],
      ['损失归约与有效更新', '03_loss_reduction_gradient_accumulation_effective_update', 3],
      ['训练状态生命周期', '04_training_state_lifecycle', 4],
      ['重算、搬运与驻留', '05_checkpointing_and_offload', 5],
      ['正确性与性能证据', '06_correctness_and_performance_evidence', 6],
    ],
    labResources,
  ),
  '/topic_discussion/quantization_compression/': taskSidebar(
    'quantization_compression',
    '量化与压缩',
    [
      ['量化对象、表示与粒度', '01_quantization_object_and_error', '0–1'],
      ['校准范围与误差验证', '02_ptq_and_qat_timing', 2],
      ['低比特适配与训练', '03_low_bit_training_adaptation', 3],
      ['推理量化与位宽分配', [
        ['权重量化与压缩', '04_weight_only_compression'],
        ['FP8 与 KV Cache 量化', '05_fp8_and_kv_cache_quantization'],
      ], 4],
      ['产物验证与采用决策', '06_deployment_and_benchmark_decision', '5–6'],
    ],
    [
      ['剪枝、蒸馏与结构稀疏', '07_pruning_distillation_and_structured_sparsity'],
      ...labResources,
    ],
  ),
  '/topic_discussion/communication_parallelism/': taskSidebar(
    'communication_parallelism',
    '通信与并行',
    [
      ['多卡约束、切分与拓扑', '01_why_parallel_and_communication'],
      ['数据并行与集合通信', '02_data_parallel_and_synchronization'],
      ['训练状态分片', '03_state_sharding_and_zero'],
      ['模型切分与设备网格', '04_pipeline_and_tensor_parallel'],
      ['专家并行与副本路由', '05_expert_parallel_and_communication_hotspots'],
      ['通信调度、剖析与重叠', '06_communication_profiling_and_overlap'],
      ['并行组合与采用决策', '07_benchmark_and_parallel_decision'],
    ],
    labResources,
  ),
  '/topic_discussion/data_engineering/': taskSidebar(
    'data_engineering',
    '数据工程与模型评测',
    [
      ['数据用途与评测目标', '00_data_lifecycle_and_contract'],
      ['采集、解析与来源记录', '01_collection_parsing_contract'],
      ['清洗、去重与评测隔离', '02_cleaning_quality_chain'],
      ['数据分布、采样与长度', '03_data_mixture_and_curriculum'],
      ['示范、合成与轨迹验证', '04_synthetic_data_and_trajectory_validation'],
      ['任务输入与运行结果', [
        ['后训练数据接口', '05_post_training_data_interfaces'],
        ['检索切块与索引更新', '07_retrieval_chunks_and_index_updates'],
        ['评测、负载与校准样本', '08_evaluation_workloads_and_calibration'],
        ['评测指标与逐样本评分', '09_model_evaluation_metrics_and_scoring'],
      ]],
      ['比较变化与保留版本', [
        ['基线比较与能力回归', '10_baseline_comparison_and_regression'],
        ['数据版本与下游验证', '06_pipeline_lineage_and_downstream_validation'],
      ]],
    ],
    labResources.filter(([, page]) => page !== 'quickstart'),
  ),
  '/topic_discussion/deployment_heterogeneous/': taskSidebar(
    'deployment_heterogeneous',
    '模型部署与异构执行',
    [
      ['候选身份与部署契约', '01_model_artifact_and_deployment_contract'],
      ['推理后端与单机执行', '02_backend_compatibility_and_single_node_execution'],
      ['设备能力与数据路径', [
        ['设备协同与数据路径', '03_device_coordination_and_data_path'],
        ['加速器与运行时兼容性', '07_accelerator_runtime_compatibility'],
      ]],
      ['多设备与分层服务', [
        ['多设备与服务分层', '04_multi_device_and_service_tiers'],
        ['端边云放置与状态交接', '08_edge_cloud_placement_and_handoff'],
      ]],
      ['可观测性与发布回归', '05_observability_regression_and_release'],
      ['异构候选与成本门槛', '06_heterogeneous_selection_and_cost_decision'],
      ['部署交付与采用决策', '/05_Integrated_Projects_and_Decisions/01_Inference_Service/index'],
    ],
    labResources.filter(([, page]) => page !== 'formula_reference'),
  ),
  '/topic_discussion/agent/': taskSidebar(
    'agent',
    'Agent 基础设施',
    [
      ['智能体全景与核心链路', '00_agent_workload_and_trace'],
      ['轨迹数据生产与验证', '01_agent_trajectory_data'],
      ['沙盒与执行环境', '02_agent_sandbox_environment'],
      ['调度、评估、协议与 Agentic RL', 'walkthrough', '3–6'],
    ],
    [
      ['判断手册', 'casebook'],
      ['术语表', 'glossary'],
      ['实验资产表', 'experiment_assets'],
    ],
  ),
  '/topic_discussion/multimodal/': taskSidebar(
    'multimodal',
    '多模态与视觉推理',
    [
      ['视觉表示与输入身份', '00_visual_representation_cnn_to_vit'],
      ['目标检测', [
        ['检测输出契约', '01_detection_yolo_to_detr'],
        ['实时检测候选', '02_realtime_detr_evolution'],
      ], '1–2'],
      ['视觉语言模型', [
        ['VLM 输入与融合', '03_vlm_architecture_and_input_contract'],
        ['多模态请求状态', '04_vlm_workload_and_cache'],
      ], '3–4'],
      ['关键路径归因', '05_multimodal_profiling_and_deployment', 5],
      ['候选交付决策', '06_multimodal_delivery_decision', 6],
    ],
    [
      ['问题链与图册', 'walkthrough'],
      ['判断手册', 'casebook'],
      ['术语表', 'glossary'],
      ['实验资产表', 'experiment_assets'],
    ],
  ),
}
