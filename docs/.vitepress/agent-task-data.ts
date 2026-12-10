import type { TopicTask } from './topic-task-data'

export const agentTasks: readonly TopicTask[] = [
  {
    number: 0,
    title: "智能体请求与执行链",
    goal: "理解一次请求如何展开成模型调用、工具动作、环境反馈和任务结果。",
    reading: [
      {
        title: "智能体工作负载与执行链",
        href: "/topic_discussion/agent/00_agent_workload_and_trace.html",
        description: "正文把多步执行的各个阶段放在一条轨迹中。",
      },
      {
        title: "一次请求怎样演变成任务",
        href: "/topic_discussion/agent/walkthrough.html#单次生成为什么不足以描述任务",
        description: "问题链用连续动作解释任务完成依赖哪些信息。",
      },
    ],
    completion: "能用一条请求轨迹标出各阶段的输入、输出、重试和最终状态。",
  },
  {
    number: 1,
    title: "工具轨迹与数据验证",
    goal: "理解工具动作与环境反馈如何记录，并判断一条轨迹能否进入数据版本。",
    reading: [
      {
        title: "轨迹数据生产与验证",
        href: "/topic_discussion/agent/01_agent_trajectory_data.html",
        description: "正文解释事件字段、执行结果和轨迹验证之间的关系。",
      },
      {
        title: "从工具反馈到数据记录",
        href: "/topic_discussion/agent/walkthrough.html#工具反馈怎样成为可用轨迹",
        description: "问题链用相邻动作与反馈说明如何判断一条轨迹是否完整。",
      },
    ],
    completion: "能用轨迹事件说明工具实际发生了什么，以及验证结果来自哪里。",
  },
  {
    number: 2,
    title: "沙盒与可复现环境",
    goal: "理解工具的输入输出约定、资源边界和环境状态怎样影响反馈的可复现性。",
    reading: [
      {
        title: "沙盒与工具执行环境",
        href: "/topic_discussion/agent/02_agent_sandbox_environment.html",
        description: "正文说明资源隔离、执行日志和环境快照各自记录什么。",
      },
      {
        title: "受控环境为什么影响结果",
        href: "/topic_discussion/agent/walkthrough.html#为什么工具必须经过受控环境",
        description: "问题链将工具权限、错误记录和可复现反馈放在同一例子里。",
      },
    ],
    completion: "能说明一次执行依赖哪些环境条件、会消耗哪些资源，以及执行记录如何支持复测。",
  },
  {
    number: 3,
    title: "多步调度与状态恢复",
    goal: "理解工具等待、可重试步骤和上下文复用如何影响多步任务的调度。",
    reading: [
      {
        title: "多步任务怎样调度和恢复",
        href: "/topic_discussion/agent/walkthrough.html#多步任务怎样调度和恢复",
        description: "这一节解释暂停、重试、恢复和缓存状态如何影响后续步骤。",
      },
    ],
    practice: [
      {
        title: "服务调度基准",
        href: "/02_PyTorch_Algorithms/70_Serving_Scheduler_Benchmark.html",
        description: "Notebook 提供批处理和排队的基础对照，用来理解模型服务这一段的调度。",
      },
    ],
    completion: "能区分可复用的任务状态和必须重新执行的步骤，并说明等待如何进入关键路径。",
  },
  {
    number: 4,
    title: "任务质量、可靠性与成本",
    goal: "把完成率、工具正确性、耗时和成本归到同一个任务及其轨迹。",
    reading: [
      {
        title: "同时评估质量、可靠性与成本",
        href: "/topic_discussion/agent/walkthrough.html#怎样同时评估质量、可靠性和成本",
        description: "这一节说明任务结果如何与调用及工具轨迹对齐。",
      },
    ],
    practice: [
      {
        title: "偏好数据与评测",
        href: "/02_PyTorch_Algorithms/50_Preference_Data_and_Evaluation.html",
        description: "Notebook 用相同的评分规则比较不同模型的回答。",
      },
    ],
    completion: "能用一份任务级记录区分生成质量问题、工具失败和服务耗时。",
  },
  {
    number: 5,
    title: "工具协议与编排选择",
    goal: "理解工具能力描述、跨组件协作和运行约束什么时候会影响协议或编排选择。",
    reading: [
      {
        title: "何时改变协议或编排框架",
        href: "/topic_discussion/agent/walkthrough.html#什么时候需要改变协议或编排框架",
        description: "这一节用可替换组件、状态传递和运维约束比较方案。",
      },
      {
        title: "可观察的执行链",
        href: "/topic_discussion/agent/00_agent_workload_and_trace.html",
        description: "正文提供比较编排方案所需的任务、动作与反馈记录。",
      },
    ],
    completion: "能针对一个任务解释工具接口和协作方式之间的依赖，以及切换方案的成本。",
  },
  {
    number: 6,
    title: "Agentic RL 的训练与评测",
    goal: "把轨迹采样、环境反馈、奖励归因和独立任务评估连到可恢复的训练流程。",
    reading: [
      {
        title: "何时进入 Agentic RL",
        href: "/topic_discussion/agent/walkthrough.html#什么时候才进入-agentic-rl",
        description: "这一节说明训练用到的工具记录和环境反馈，以及怎样用独立任务判断完成率有没有提高。",
      },
    ],
    practice: [
      {
        title: "环境轨迹与奖励归因",
        href: "/02_PyTorch_Algorithms/PT-AGENTIC-RL_Environment_Trajectory_and_Credit_Assignment.html",
        description: "Notebook 用一次环境交互说明动作、观测和奖励之间的联系。",
      },
      {
        title: "实验环境与验证顺序",
        href: "/topic_discussion/agent/experiment_assets.html#验证顺序",
        description: "实验表列出现有例子能验证什么，以及哪些完成率、执行耗时和资源数据还缺测量。",
      },
    ],
    completion: "能指出奖励来自哪些环境事件，以及如何用独立任务检查学到的行为。",
  },
]
