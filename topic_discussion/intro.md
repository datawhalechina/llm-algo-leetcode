# 专题路线总览

按 Part 学习可以建立基础，专题则围绕同一个问题串起不同 Part 的机制、Notebook 和项目。[专题总览](https://hugging-infra.datawhale.cc/learn/topics.html)收录 13 个专题和各自的 Task 入口。

![专题路线：主学习路线、横向工程能力、领域专题与项目收口](../docs/public/topic_discussion/topic_discussion_overview.svg)

<a id="如何使用专题路线"></a>
<a id="五条主学习路线"></a>
<a id="横向工程专题"></a>
<a id="领域专题"></a>
<a id="基础支撑专题"></a>

## 从现象选择入口

| 遇到的问题 | 对应路线 |
|:---|:---|
| 模型的结构怎样影响预测、梯度和参数更新？ | [模型架构与训练](./model_architecture_and_training/intro.md)，包含[架构演进](./llm_architecture_evolution/intro.md)和[反向传播与训练机制](./backpropagation_training_mechanism/intro.md)两条可独立阅读的路线。 |
| 微调、偏好或奖励信号改变了哪些模型行为？ | [后训练优化](./post_training_optimization/intro.md)讲训练方法和效果评测，[数据工程](./data_engineering/intro.md)讲样本来源与评测集。 |
| 请求慢在等待、计算还是调度？ | [推理优化](./inference_optimization/intro.md)拆解请求链路，[性能优化](./performance_optimization/intro.md)给出测量、定位和复测方法。 |
| 内核、融合或跨设备执行还有多少优化空间？ | [算子优化](./operator_optimization/intro.md)比较内核与编译路径，[通信与并行](./communication_parallelism/intro.md)解释多设备间的数据交换和等待。 |
| 降低精度后，模型能否在目标设备上稳定运行？ | [量化与压缩](./quantization_compression/intro.md)比较质量和资源，[模型部署与异构执行](./deployment_heterogeneous/intro.md)核对后端与设备支持。 |

[Agent](./agent/intro.md)讨论多步工具执行和任务轨迹，[多模态](./multimodal/intro.md)讨论视觉输入、检测与视觉语言模型。两者沿用推理、评测和部署方法，并有各自的任务指标。

<a id="模型评测与决策的跨专题分工"></a>
<a id="统一模型角色与结果可比性"></a>
<a id="统一执行栈角色与版本口径"></a>
<a id="统一证据与项目复用"></a>

## 跨专题实验参考

- [模型评测与采用决策](./post_training_optimization/10_evaluation_and_adoption_decision.md)解释怎样用固定任务判断模型质量、记录失败并比较候选。
- [模型、执行栈与环境资产表](../docs/gpu_environment_assets.md)登记模型角色、版本和后端用途。能运行功能基线，只能说明该功能路径可用。比较性能还需要统一模型版本、输入、负载与质量条件，并记录实际运行环境。
- [测量与诊断方法](./performance_optimization/methods/intro.md)汇集跨专题可复用的测量方法。实验结论以对应 Notebook 和项目记录中的条件为准。

## Part 05 收口

[Part 05 综合项目](../05_Integrated_Projects_and_Decisions/intro.md)把几条路线放进同一个实验。各项目独立固定输入、负载和质量门槛，测量候选方案，并给出采用、调优或拒绝的依据。
