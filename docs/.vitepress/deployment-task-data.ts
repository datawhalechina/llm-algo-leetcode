import type { TopicTask } from './topic-task-data'

export const deploymentTasks: readonly TopicTask[] = [
  {
    number: 0,
    title: "模型文件与部署要求",
    goal: "认清可部署的模型候选包含哪些文件、版本与输入输出约定。",
    reading: [
      {
        title: "模型文件、配置与运行要求",
        href: "/topic_discussion/deployment_heterogeneous/01_model_artifact_and_deployment_contract.html",
        description: "正文说明怎样记录权重、配置和分词器版本，以便用同一份文件重新加载和测试。",
      },
    ],
    practice: [
      {
        title: "模型状态与持久化",
        href: "/00_Prerequisites/10_PyTorch_State_dict_and_Persistence.html",
        description: "Notebook 展示模型状态保存、恢复及加载时的检查。",
      },
    ],
    completion: "能用一份候选清单说明权重、配置、分词器和运行环境的对应关系。",
  },
  {
    number: 1,
    title: "后端兼容与单机推理",
    goal: "区分后端能否加载模型、能否走预期执行路径，以及服务指标表现如何。",
    reading: [
      {
        title: "后端兼容与单机执行",
        href: "/topic_discussion/deployment_heterogeneous/02_backend_compatibility_and_single_node_execution.html",
        description: "正文把模型配置、后端能力和执行路径分开说明。",
      },
    ],
    practice: [
      {
        title: "浮点推理服务基线",
        href: "/02_PyTorch_Algorithms/66_Inference_Performance_Comparison.html",
        description: "Notebook 展示固定输入和运行条件下的推理测量与对照。",
      },
    ],
    completion: "能用同一模型和工作负载说明不同后端的支持范围与测量结果。",
  },
  {
    number: 2,
    title: "设备能力与数据路径",
    goal: "追踪输入、权重、缓存和输出的位置，理解设备和运行时会在何处引入搬运或同步。",
    reading: [
      {
        title: "设备协作与数据路径",
        href: "/topic_discussion/deployment_heterogeneous/03_device_coordination_and_data_path.html",
        description: "正文解释数据跨设备移动时的依赖与代价。",
      },
      {
        title: "加速器与运行时兼容",
        href: "/topic_discussion/deployment_heterogeneous/07_accelerator_runtime_compatibility.html",
        description: "正文说明精度、算子覆盖、格式和内存约束怎样影响执行。",
      },
    ],
    practice: [
      {
        title: "异构加速器与运行时约束",
        href: "/01_Hardware_Math_and_Systems/34_Heterogeneous_Accelerators_and_Runtime_Constraints.html",
        description: "Notebook 展示如何对照设备能力与工作负载要求。",
      },
    ],
    completion: "能指出一条数据路径上的驻留、复制和同步点，并说明某个后端的设备限制。",
  },
  {
    number: 3,
    title: "多设备与分层服务",
    goal: "比较服务副本、模型切分、预填充与解码分离，以及端边云的不同放置。",
    reading: [
      {
        title: "多设备与分层服务",
        href: "/topic_discussion/deployment_heterogeneous/04_multi_device_and_service_tiers.html",
        description: "正文比较复制、切分和分离阶段后改变的请求路径。",
      },
      {
        title: "端边云放置与交接",
        href: "/topic_discussion/deployment_heterogeneous/08_edge_cloud_placement_and_handoff.html",
        description: "正文说明跨层传递所需状态，以及网络波动和失败怎样影响执行。",
      },
    ],
    practice: [
      {
        title: "异构预填充与解码",
        href: "/02_PyTorch_Algorithms/39_Hetero_PD_and_Serving_Tiers.html",
        description: "Notebook 展示分离阶段和选择服务层时的数据搬运。",
      },
    ],
    completion: "能解释一种部署设计应对了哪个容量或服务瓶颈，以及新增了哪段通信或协调。",
  },
  {
    number: 4,
    title: "可观测性与发布回归",
    goal: "用实际执行路径和可重复的回归用例检查服务候选。",
    reading: [
      {
        title: "可观测性、回归与发布",
        href: "/topic_discussion/deployment_heterogeneous/05_observability_regression_and_release.html",
        description: "正文说明怎样把测试请求与模型文件、运行环境和发布前后的测量结果对应起来。",
      },
      {
        title: "基准设计与回归验证",
        href: "/topic_discussion/performance_optimization/methods/06_benchmark_design_and_regression_validation.html",
        description: "方法篇解释如何固定比较条件并判断差异是否可信。",
      },
    ],
    practice: [
      {
        title: "量化服务性能剖析",
        href: "/02_PyTorch_Algorithms/83_Quantized_Serving_Profile_Benchmark.html",
        description: "Notebook 展示如何核对量化执行路径和服务指标。",
      },
    ],
    completion: "能区分运行路径改变、质量下降和性能回归，并说明它们需要哪些记录。",
  },
  {
    number: 5,
    title: "异构方案与成本",
    goal: "在兼容、容量与质量均合格的候选中比较服务目标、运行成本和维护条件。",
    reading: [
      {
        title: "异构选择与成本决策",
        href: "/topic_discussion/deployment_heterogeneous/06_heterogeneous_selection_and_cost_decision.html",
        description: "正文比较哪些方案能在目标设备上运行、质量和延迟是否达标，以及运行成本是多少。",
      },
    ],
    practice: [
      {
        title: "总拥有成本模型",
        href: "/01_Hardware_Math_and_Systems/33_TCO_and_Cost_Model.html",
        description: "Notebook 用设备、利用率和运营条件估算成本。",
      },
      {
        title: "量化产物评估项目",
        href: "/02_PyTorch_Algorithms/82_Quantization_Artifact_Evaluation_Project.html",
        description: "Notebook 检查量化模型能否加载，并用输出质量和服务耗时比较可用方案。",
      },
    ],
    completion: "能写清影响结论的负载和成本假设，并指出哪些变化会让候选失去优势。",
  },
  {
    number: 6,
    title: "部署交付与回退条件",
    goal: "这里说明如何记录服务配置和复测结果，以及服务异常时何时使用降级配置或切回旧版本。",
    reading: [
      {
        title: "推理服务综合项目",
        href: "/05_Integrated_Projects_and_Decisions/01_Inference_Service/index.html",
        description: "项目主页汇总实施说明、配置模板和验证要求。",
      },
    ],
    practice: [
      {
        title: "单卡部署比较",
        href: "/02_PyTorch_Algorithms/72_Multi_Model_Deployment_Comparison.html",
        description: "Notebook 在同一张 GPU 上比较几种部署方案的输出质量和服务性能。",
      },
      {
        title: "分布式推理项目",
        href: "/02_PyTorch_Algorithms/81_Distributed_Inference_Project.html",
        description: "Notebook 展示多设备候选的部署与测量。",
      },
    ],
    completion: "能说明哪种配置适合当前请求量和设备，并记录怎样复跑测试、怎样切回原先的配置。",
  },
]
