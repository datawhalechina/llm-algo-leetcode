# 大模型后训练（Post-Training）技术演进全览

本文聚焦大语言模型后训练的主要技术路线，梳理监督微调、参数高效适配、人类偏好对齐、推理强化学习、可验证奖励、知识蒸馏和 Agentic RL 的演进关系。

预训练提供通用语言能力。后训练进一步调整模型的任务行为、偏好、推理策略和工具使用能力。本文将预训练历史压缩为必要背景，重点讨论后训练方法及其工程约束。

**阅读顺序：** 本文 `history_future.md` 是本专题的主文档，建议首先阅读。需要进一步了解策略优化理论、算法历史细节、Agentic RL 与训练系统演进时，再阅读补充文档 [extension.md：后训练优化发展历史与趋势](./extension.md)。

---

## 大模型后训练技术时间轴路线图

| 时间节点 | 代表技术 / 里程碑 | 核心定位与突破 |
| :--- | :--- | :--- |
| **1992 年** | **REINFORCE** | 建立基于采样回报的策略梯度方法，为后续策略优化提供基础。[1] |
| **2012 年** | **AlexNet** | 展示大规模监督训练的特征学习能力，为后续迁移学习提供重要案例。[2] |
| **2015 年** | **Knowledge Distillation** | 建立教师模型向学生模型迁移知识的经典框架。[3] |
| **2017 年** | **PPO / RLHF** | PPO 提出裁剪策略目标；人类偏好学习推动奖励模型与策略优化结合。[4][5] |
| **2018 年** | **ULMFiT / ELMo / GPT-1 / BERT** | NLP 预训练与迁移学习范式逐步确立。[6–9] |
| **2019 年** | **RLOO 基线思想** | 多次采样并利用留一基线降低 REINFORCE 估计方差。[10] |
| **2021 年** | **FLAN / T0 / LoRA** | 多任务指令微调推动通用指令遵循；LoRA 降低参数更新成本。[13–15] |
| **2022 年** | **InstructGPT / Constitutional AI / ChatGPT** | SFT、偏好建模与 RLHF 形成主流后训练流程；AI Feedback 扩展偏好监督来源。[16–18] |
| **2023 年** | **DPO / QLoRA / PRM / Toolformer / GKD / MiniLLM** | 偏好优化、低显存微调、过程监督、工具使用和教师—学生蒸馏同步发展。[21–26] |
| **2024 年** | **o1 / KTO / RLOO / GRPO / ORPO / SimPO / RLVR** | 推理强化学习受到关注；单条二元反馈、无 Critic 基线、组内相对优化、无参考模型偏好优化和可验证奖励持续发展。[27–33] |
| **2025 年** | **DeepSeek-R1 / DAPO / Dr.GRPO / GSPO / AReaL / 工业界 OPD** | 推理强化学习、GRPO 改进、异步 RL 系统和在策略蒸馏进一步发展。[34–39] |
| **2026 年** | **Score Centering / Regularized Score Centering** | 研究重点延伸至 Training-Inference Mismatch、Off-policy Drift 和异步训练稳定性。[41][42] |

时间轴用于定位主要研究节点，不代表所有方法属于同一算法谱系。SFT、DPO、GRPO、RLVR 和 OPD 对应不同的训练信号或优化机制。正文以 [n] 标注引用，文末使用连续编号统一列出参考文献。

---

## 一、预训练与后训练的关系

预训练通常使用海量文本进行自监督学习。自回归语言模型主要通过 Next Token Prediction 学习语言模式、知识和通用表示。

2018 年前后，ULMFiT、ELMo、GPT-1 和 BERT 等工作推动 NLP 预训练与下游迁移范式成熟。[6–9] 后训练则在预训练模型基础上，使用示范数据、偏好反馈、奖励信号或教师反馈，调整模型的目标行为。

本文不再展开预训练模型的发展史。后续内容聚焦模型获得通用能力之后，如何选择监督信号、优化方法和训练系统。

---

## 二、监督微调与参数高效微调（SFT & PEFT）

### 1. SFT：监督微调与指令微调

SFT（Supervised Fine-Tuning）通常位于基座模型预训练之后。模型使用输入与目标回答组成的示范数据继续训练。面向多任务和通用对话的 SFT，也常称为指令微调（Instruction Tuning）。

**关键演进节点：**

- **多任务指令微调（2021 年前后）：** FLAN、T0 将不同 NLP 任务转化为自然语言指令模板，研究模型对未见任务的 Zero-shot 泛化。[14][15]
- **对齐流程确立（2022 年）：** InstructGPT 将 SFT 作为对齐流程的起点，先使用高质量人类示范数据训练初始策略。[16]
- **数据质量受到重视（2023 年）：** Self-Instruct 探索模型生成指令数据；LIMA 使用 1,000 条精心整理的示范样本研究高质量数据的作用。[19][20]
- **推理冷启动与蒸馏（2024—2025 年）：** 推理模型使用长思维链（Long-CoT）示范进行冷启动，也使用高质量推理轨迹向较小模型迁移能力。[34]

对自回归语言模型，SFT 通常最小化目标回答 Token 的负对数似然：

$$
\mathcal L_{\mathrm{SFT}}(\theta)
=
-\mathbb E_{(x,y)\sim\mathcal D}
\left[
\sum_{t=1}^{|y|}
\log \pi_\theta(y_t\mid x,y_{<t})
\right].
$$

其中，$x$ 是输入，$y$ 是示范回答。实际训练通常通过 Label Mask 选择参与 Loss 计算的回答 Token。Prompt、Padding 和多轮对话中的监督边界由数据模板与训练实现决定。

SFT 让模型模仿高质量示范，学习任务格式、回答风格、指令遵循和示范中的解题行为。但 SFT 主要提供正向示范，缺少对错误回答的显式负向反馈。训练数据覆盖不足或示范质量不稳定，也会限制模型的泛化能力。

### 2. LoRA：低秩适配（2021 年）

全参数微调需要更新模型全部参数。模型规模增大后，梯度、优化器状态和训练激活会带来较高的显存与计算成本。

LoRA（Low-Rank Adaptation）冻结预训练权重，在目标线性层中加入可训练的低秩矩阵。权重更新可写为：

$$
W'=W_0+sBA,
$$

其中，$W_0$ 是冻结权重，$A$ 和 $B$ 是低秩可训练矩阵，$s$ 是缩放系数。

LoRA 将训练更新限制在低秩适配器中。原论文在 GPT-3 175B 实验中报告，可训练参数量减少约 10,000 倍，GPU 显存需求降低约 3 倍，同时保持接近全参数微调的效果。[13] 这些数字对应论文中的实验配置，不应直接推广到所有模型和训练任务。

### 3. QLoRA：量化低秩适配（2023 年）

QLoRA 将低比特量化与 LoRA 结合。它冻结量化后的基础模型，仅通过 LoRA 适配器更新参数。其主要技术包括：[21]

1. **4-bit NormalFloat（NF4）：** 面向近似正态分布权重设计的 4-bit 数据类型。
2. **Double Quantization：** 对量化常数再次量化，降低量化元数据开销。
3. **Paged Optimizers：** 利用统一内存管理缓解训练中的显存峰值。

QLoRA 论文展示了在单张 48 GB GPU 上微调 65B 模型的方案。该结果说明量化基座能够显著降低微调门槛，但实际可训练规模仍取决于序列长度、批量、优化器和实现配置。[21]

---

## 三、人类偏好对齐演进：从 RLHF 到无参考模型优化

### 1. RLHF：基于人类反馈的强化学习（2017—2022 年）

传统强化学习通常需要明确的奖励函数。但语言回答的有用性、真实性和表达质量难以完全用规则定义。

Christiano 等人于 2017 年研究从人类偏好中学习奖励。标注者比较不同候选行为，奖励模型再拟合这些偏好关系。[4] 随后，Ziegler 等人和 Stiennon 等人将偏好学习与语言模型微调结合。[11][12]

2022 年，InstructGPT 将 SFT、Reward Modeling 和 PPO 组织为经典 RLHF 流程。[16]

```text
Pretrained Model
       |
       v
Supervised Fine-Tuning
       |
       v
SFT Policy
       |
       v
Collect Human Preferences
       |
       v
Reward Model
       |
       v
PPO Policy Optimization
       |
       v
Aligned Model
```

三个阶段承担不同作用：

1. **SFT：** 使用人工示范训练初始策略。
2. **Reward Modeling：** 使用人类偏好比较训练奖励模型。
3. **PPO：** 使用奖励模型优化策略，并通过参考策略约束控制策略偏移。

InstructGPT 研究报告，经过对齐的 1.3B 模型在人类偏好评估中可以胜过 175B 的原始 GPT-3。[16] ChatGPT 的发布进一步推动 RLHF 范式普及。[18]

### 2. DPO：直接偏好优化（2023 年）

传统 RLHF 通常需要单独训练 Reward Model，再通过 PPO 在线优化策略。DPO（Direct Preference Optimization）从带 KL 约束的奖励最大化目标出发，将奖励函数重参数化为策略与参考策略的对数概率比。这样，模型可以直接使用离线偏好对进行训练。[22]

DPO 的典型目标为：

$$
\begin{aligned}
\mathcal L_{\mathrm{DPO}}(\theta)
= -\mathbb E_{(x,y_w,y_l)}
\log\sigma\Bigg(
\beta\Big[
&\log\frac{\pi_\theta(y_w\mid x)}
{\pi_{\mathrm{ref}}(y_w\mid x)}
\\
-&\log\frac{\pi_\theta(y_l\mid x)}
{\pi_{\mathrm{ref}}(y_l\mid x)}
\Big]
\Bigg).
\end{aligned}
$$

其中，$y_w$ 是优选回答，$y_l$ 是非优选回答，$\pi_{\mathrm{ref}}$ 是参考策略，$\beta$ 控制偏好目标相对参考策略的约束强度。

标准 DPO 不需要单独训练 Reward Model，也不需要执行 PPO 式在线 Rollout。它直接使用已有偏好对更新策略。但标准 DPO 仍依赖参考策略，也依赖离线偏好数据。若任务需要当前策略持续探索并获取新反馈，仍需考虑在线优化路线。

### 3. KTO：前景理论优化（2024 年）

DPO 需要同一输入下的优选与非优选回答对。但实际业务可能只有点赞、点踩等单条反馈，无法稳定构造成对偏好数据。

KTO（Kahneman-Tversky Optimization）借鉴前景理论（Prospect Theory），使用单条回答的正向或负向反馈训练模型。它不要求每条正向样本都配有同一输入下的负向样本。[27]

KTO 扩展了偏好优化可使用的数据形态。它更适合只有二元反馈的数据条件，但仍需要明确反馈标签的含义，并检查正负样本分布和噪声。

### 4. ORPO：优势比偏好优化（2024 年）

ORPO（Odds Ratio Preference Optimization）在 SFT 负对数似然目标中加入优势比惩罚项。模型在学习优选回答的同时，拉大优选回答与劣选回答的生成赔率比。

ORPO 将指令微调与偏好优化整合到单阶段训练中，不需要加载独立参考模型。[30]

### 5. SimPO：简单偏好优化（2024 年）

SimPO（Simple Preference Optimization）使用回复序列的长度归一化平均对数概率构造隐式奖励。它不需要独立参考模型，并在目标函数中加入目标奖励间隔 $\gamma>0$，要求优选回答的奖励高于劣选回答。[31]

### 6. 偏好优化方法对比

| 方法 | 反馈形式 | 是否需要参考模型 | 主要特点 |
| :--- | :--- | :--- | :--- |
| RLHF + PPO | 人类偏好对训练 Reward Model | 需要参考策略约束 | 通过奖励模型和在线策略优化完成对齐 |
| DPO | 成对偏好数据 | 需要 | 直接使用策略与参考策略的对数概率比 |
| KTO | 单条正负反馈 | 按目标实现需要参考策略 | 不要求构造偏好对 |
| ORPO | 成对偏好数据 | 不需要独立参考模型 | 联合 SFT 与偏好优化 |
| SimPO | 成对偏好数据 | 不需要 | 使用长度归一化奖励与目标间隔 |

这些方法不是依次替代关系。选择方法时，应先检查反馈数据的形态，再考虑参考模型成本和训练流程复杂度。

---

## 四、强化学习算法演进：去 Critic 化浪潮

在线强化学习需要从策略采样结果中构造更新信号。PPO 使用价值模型估计状态价值；RLOO 和 GRPO 则利用同一 Prompt 下的多条回答构造基线，减少对独立 Critic 的依赖。

### 1. PPO：近端策略优化（2017 年）

PPO（Proximal Policy Optimization）针对普通策略梯度对更新步长敏感、TRPO 实现复杂等问题，提出裁剪目标。它允许对同一批采样数据执行多轮梯度更新，同时限制概率比偏离旧策略的程度。[5]

$$
r_t(\theta)=
\frac{\pi_\theta(a_t\mid s_t)}
{\pi_{\theta_{\mathrm{old}}}(a_t\mid s_t)}
$$

$$
L^{\mathrm{CLIP}}(\theta)=
\mathbb E_t\left[
\min\left(
r_t(\theta)\hat A_t,
\operatorname{clip}
(r_t(\theta),1-\epsilon,1+\epsilon)\hat A_t
\right)
\right].
$$

在经典 LLM PPO-RLHF 实现中，训练通常涉及四种模型角色：

- **Policy：** 当前需要更新的策略模型。
- **Reference：** 提供参考分布，用于计算 KL 约束。
- **Reward Model：** 对采样回答进行评分。
- **Value / Critic：** 估计状态价值，辅助构造优势。

四种角色不一定同时驻留在 GPU。实际显存峰值取决于模型放置、卸载、缓存和阶段调度。PPO 的 Critic 还需要额外训练，其稳定性和资源成本会影响整体训练流程。

### 2. RLOO：留一法 REINFORCE 优化（2019 / 2024 年）

Kool 等人于 2019 年研究了通过多次采样构造 REINFORCE 方差缩减基线的方法。[10] 2024 年，Ahmadian 等人将 RLOO（REINFORCE Leave-One-Out）系统应用于 LLM 人类反馈优化。[28]

对同一个 Prompt 采样 $K$ 条回答。评估第 $i$ 条回答时，使用其余 $K-1$ 条回答的平均奖励作为基线：

$$
b_{-i}=\frac{1}{K-1}\sum_{j\ne i}R_j,
\qquad
A_i=R_i-b_{-i}.
$$

留一基线不包含当前回答自身的奖励。因此，在给定 Prompt 和其他样本的条件下，该基线不依赖当前回答的动作。RLOO 可以省去独立 Critic，但仍需要多条回答的采样、奖励计算和组内状态管理。

### 3. GRPO：组相对策略优化（2024 年）

DeepSeekMath 提出 GRPO（Group Relative Policy Optimization）。它针对同一个问题采样一组回答，再利用组内奖励的相对关系构造优势，不需要单独训练 Critic。[29]

对同一个输入 $q$，采样 $G$ 个输出 $o_1,\ldots,o_G$，得到奖励 $r_1,\ldots,r_G$。一种常见的组内标准化优势为：

$$
\hat A_i=
\frac{r_i-\operatorname{mean}(r_1,\ldots,r_G)}
{\operatorname{std}(r_1,\ldots,r_G)}.
$$

GRPO 再结合策略概率比、裁剪目标和 KL 正则项更新策略。实际实现可能在奖励组合、标准差处理和 Loss Reduction 上存在差异。

GRPO 减少了 Critic 带来的模型和显存开销，但仍需生成多个候选回答并计算奖励。如果组内奖励完全相同，组内相对优势可能缺乏区分度。组大小、奖励尺度和 Loss Reduction 也会影响梯度贡献。

### 4. RLOO 与 GRPO 的区别

| 对比维度 | RLOO | GRPO |
| :--- | :--- | :--- |
| 基线 | 排除当前回答后的其他回答奖励均值 | 包含当前回答的组内奖励均值 |
| 标准差归一化 | 留一优势本身不要求标准差归一化 | 常见实现使用组内标准差归一化 |
| 优势粒度 | 回答级留一比较 | 组内回答级相对比较 |
| 共同点 | 使用同一 Prompt 的多条回答构造基线 | 使用同一 Prompt 的多条回答构造基线 |
| 系统代价 | 需要多样本采样和奖励计算 | 需要多样本采样和奖励计算 |

二者都减少了对独立 Critic 的依赖，但不能视为同一个算法。基线定义、归一化方式和策略目标仍有区别。

### 5. DAPO：解耦裁剪与动态采样策略优化（2025 年）

DAPO（Decoupled Clip and Dynamic Sampling Policy Optimization）针对长思维链 RL 训练中的熵坍塌、零方差样本组、长序列损失归约和输出过长等问题，提出四项改进：[35]

1. **Clip-Higher：** 使用非对称裁剪，放宽策略更新上界，鼓励模型探索低概率推理路径。
2. **Dynamic Sampling：** 过滤组内奖励完全相同的样本组，并动态补充有效样本。
3. **Token-Level Policy Gradient Loss：** 按批次内有效 Token 归约策略损失，改变不同长度回答的梯度贡献。
4. **Overlong Reward Shaping：** 对超过长度阈值的回答施加平滑惩罚，抑制无意义的超长输出。

DAPO 展示了 GRPO 训练配方仍有多个可调整环节。不同改进针对不同失效模式，不应把 DAPO 理解为 GRPO 的简单替代版本。

### 6. 后续改进：Dr.GRPO 与 GSPO

Dr.GRPO 从目标函数角度分析 GRPO 类训练中的长度偏差等问题，强调 Loss Reduction 和归一化方式会影响优化结果。[36]

GSPO（Group Sequence Policy Optimization）将重要性比率与裁剪粒度扩展到序列级，研究长序列训练中的策略更新稳定性。[37]

这些方法分别针对长度偏差和序列级更新问题。实际收益仍取决于任务、模型和训练实现。

---

## 五、可验证奖励与同策略蒸馏：推理与高效迁移新范式

### 1. RLVR：可验证奖励的强化学习（2024—2025 年）

RLVR（Reinforcement Learning with Verifiable Rewards）使用可自动检查的任务结果构造奖励，而不完全依赖人类偏好或学习得到的 Reward Model。

数学、代码和形式化证明任务可以使用程序化验证器：

- **数学题：** 检查最终答案，或使用符号工具验证结果。
- **编程题：** 执行测试用例，检查程序输出。
- **形式化证明：** 使用证明检查器验证证明结果。

DeepSeekMath 已在数学推理训练中使用规则奖励和可验证结果。[29] Tülu 3 进一步使用并明确提出 RLVR 这一术语。[32] DeepSeek-R1-Zero 展示了基于规则奖励进行推理强化学习的路线；DeepSeek-R1 则结合冷启动数据、推理 RL、拒绝采样和后续监督训练等阶段，形成多阶段训练流程。[34]

RLVR 的主要优势是奖励具有可检查依据，能够降低部分主观标注成本。但 RLVR 依赖 Verifier 的覆盖范围和正确性。验证器遗漏边界条件或存在漏洞时，模型仍可能优化验证器，而不是任务本身。

RLVR 也不等于所有任务都能使用二元规则奖励。开放式任务仍可能需要 Reward Model、人类反馈或其他评价信号。

### 2. OPD：在策略蒸馏（2023—2025 年）

知识蒸馏（Knowledge Distillation，KD）通过教师模型向学生模型迁移行为或概率分布。[3]

传统离线蒸馏（Offline KD）通常让学生模仿教师预先生成的固定回答。学生推理时却会访问自己生成的前缀。训练轨迹与部署轨迹因此可能出现分布错位，形成 Exposure Bias。

GKD（Generalized Knowledge Distillation）让学生在固定轨迹或自身生成的轨迹上接受教师反馈。学生先生成回答，冻结教师再对学生访问的前缀提供下一 Token 分布，学生据此更新。[26]

MiniLLM 研究了使用 Reverse KL 进行生成式语言模型蒸馏的路线。[25] 它与 GKD 都属于教师—学生知识迁移，但不能将 MiniLLM 与 GKD 视为同一个算法。

2025 年 10 月，Thinking Machines Lab 发布了在策略蒸馏技术文章和开源实现，进一步展示了 OPD 在模型行为迁移中的工程实践。[39]

| 蒸馏路线 | 轨迹来源 | 教师提供的信号 | 主要关注点 |
| :--- | :--- | :--- | :--- |
| Offline KD | 教师预先生成的固定回答 | 固定回答或离线分布 | 模仿教师轨迹 |
| On-Policy Distillation | 当前学生生成的回答 | 学生访问前缀上的教师分布 | 缩小训练与学生实际生成轨迹之间的分布差异 |
| GKD | 可混合固定轨迹与学生在策略轨迹 | 对应前缀上的教师分布 | 联合选择轨迹来源与分布比较目标 |

OPD 的核心变化是轨迹由谁生成。学生不再只学习教师走过的固定路径，而是能够在自身访问的前缀上接收教师反馈。这有助于缓解训练—推理前缀错位，但不意味着所有 Exposure Bias 都会消失。

---

## 六、Agentic RL 与后训练系统演进（2023—2026）

Agentic RL 将训练对象从单轮回答扩展到多轮交互。模型执行动作，环境返回观察，模型再根据新状态决定下一步行动。异步 RL 则进一步解耦 Rollout 与 Training。

### 1. 从 Tool Use 到 Agentic RL

Toolformer 展示了模型学习何时调用工具、如何生成参数和利用工具结果的路线。它是工具使用研究的前驱，不等同于完整 Agentic RL。[24]

```text
Task → State → Action → Tool / Environment
  ↑                         |
  └────── Observation ←─────┘
             |
       Reward / Update
```

Agentic RL 的核心变化是状态和动作跨多个步骤关联。训练需要处理工具执行、环境反馈、轨迹采样和任务奖励。

### 2. 长时序任务的稳定性问题

长时序任务主要面临三类挑战：

- **奖励归因：** 终局奖励稀疏，早期动作的 Credit Assignment 更困难。
- **轨迹成本：** 长轨迹增加采样、训练和显存成本，也扩大错误累积风险。
- **策略稳定性：** 环境状态持续变化，模型需要探索、重试和恢复失败任务。

因此，不能将单轮 GRPO 原样搬到多轮工具任务。环境状态、动作依赖和奖励归因都会改变训练问题。[40]

### 3. 从同步 Rollout 到异步 RL

同步 RL 通常等待一个批次的 Rollout 全部完成，再执行训练更新。长短轨迹差异会造成长尾等待。异步 RL 解耦 Rollout 与 Training，使采样和参数更新并行推进。

AReaL 是代表性系统。NeurIPS 2025 正式论文报告最高 2.77 倍训练加速；早期 arXiv 版本报告 2.57 倍。两者对应不同论文版本，结果只适用于论文实验配置。[38]

异步训练还会引入 Policy Staleness、Off-policy Bias、Importance Sampling 方差和策略版本不一致等问题。系统必须记录生成策略版本、训练版本和轨迹消费状态。

### 4. 系统正确性与前沿研究

系统检查需要覆盖行为策略 Log Probability、策略版本、Importance Sampling Ratio、动作 Mask、Reward、Advantage、KL 和重复消费。效率优化则关注长尾等待、负载均衡、数据传输和阶段重叠。吞吐提升不能替代算法正确性验证。

Training-Inference Mismatch（TIM）指训练引擎与推理引擎对同一上下文计算出不同 Token 概率。2026 年的 Score Centering 研究提出加性校正以缓解 Drift；RSC 进一步加入 Reverse KL 正则，限制 Learner 与 Behavior Policy 的偏离。[41][42] 这些方法仍处于研究阶段，不能视为 Importance Sampling 的通用替代方案。

---

## 七、未来趋势与开放问题

研究重点集中在奖励可靠性、长时序任务和系统正确性。

### 1. Reward Reliability：奖励信号是否可靠

强化学习优化奖励函数，而非真实目标。Verifier 覆盖不足、Reward Model 偏差或多目标冲突，都可能引发 Reward Hacking。研究需要提高奖励校准、边界覆盖和评价可审计性。

核心问题是：**如何确保模型优化的奖励真正对应任务目标？**

### 2. Long-horizon Agent Learning：长时序任务中的学习与稳定性

长轨迹中的 Credit Assignment、稀疏奖励探索和错误恢复仍然困难。环境变化影响策略泛化，长短轨迹混合训练也会改变梯度贡献。

核心问题是：**如何让模型持续完成多轮任务，同时避免错误累积和策略退化？**

### 3. Efficient and Correct RL Systems：兼顾实现正确性与执行效率

异步 Rollout、Policy Staleness、Off-policy Correction、TIM 和分布式数据一致性持续影响训练系统。系统评价需同时报告有效吞吐、更新正确性和最终能力收益。

核心问题是：**如何在保证算法语义的前提下提高有效训练吞吐？**

---

## 补充阅读

本文优先呈现后训练技术时间轴和核心方法路线。若需要更完整的理论背景、算法演进过程，以及 Agentic RL、异步 RL 和开放问题的补充讨论，请继续阅读 [extension.md：后训练优化发展历史与趋势](./extension.md)。

补充文档用于扩展理解，不改变本文作为专题主入口的定位。
---

## 参考文献

1. Williams, R. J. (1992). *Simple Statistical Gradient-Following Algorithms for Connectionist Reinforcement Learning*. [DOI](https://doi.org/10.1007/BF00992696)
2. Krizhevsky, A., Sutskever, I., & Hinton, G. E. (2012). *ImageNet Classification with Deep Convolutional Neural Networks*. NeurIPS 2012. [论文页面](https://papers.nips.cc/paper/4824-imagenet-classification-with-deep-convolutional-neural-networks)
3. Hinton, G., Vinyals, O., & Dean, J. (2015). *Distilling the Knowledge in a Neural Network*. [arXiv:1503.02531](https://arxiv.org/abs/1503.02531)
4. Christiano, P. F., et al. (2017). *Deep Reinforcement Learning from Human Preferences*. [arXiv:1706.03741](https://arxiv.org/abs/1706.03741)
5. Schulman, J., et al. (2017). *Proximal Policy Optimization Algorithms*. [arXiv:1707.06347](https://arxiv.org/abs/1707.06347)
6. Howard, J., & Ruder, S. (2018). *Universal Language Model Fine-tuning for Text Classification*. [arXiv:1801.06146](https://arxiv.org/abs/1801.06146)
7. Peters, M. E., et al. (2018). *Deep Contextualized Word Representations*. [arXiv:1802.05365](https://arxiv.org/abs/1802.05365)
8. Radford, A., et al. (2018). *Improving Language Understanding by Generative Pre-Training*. [论文 PDF](https://cdn.openai.com/research-covers/language-unsupervised/language_understanding_paper.pdf)
9. Devlin, J., Chang, M.-W., Lee, K., & Toutanova, K. (2018). *BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding*. [arXiv:1810.04805](https://arxiv.org/abs/1810.04805)
10. Kool, W., van Hoof, H., & Welling, M. (2019). *Buy 4 REINFORCE Samples, Get a Baseline for Free!*. ICLR 2019 Workshop. [论文 PDF](https://openreview.net/pdf?id=r1lgTGL5DE)
11. Ziegler, D. M., et al. (2019). *Fine-Tuning Language Models from Human Preferences*. [arXiv:1909.08593](https://arxiv.org/abs/1909.08593)
12. Stiennon, N., et al. (2020). *Learning to Summarize with Human Feedback*. [arXiv:2009.01325](https://arxiv.org/abs/2009.01325)
13. Hu, E. J., et al. (2021). *LoRA: Low-Rank Adaptation of Large Language Models*. [arXiv:2106.09685](https://arxiv.org/abs/2106.09685)
14. Wei, J., et al. (2022). *Finetuned Language Models Are Zero-Shot Learners*. [arXiv:2109.01652](https://arxiv.org/abs/2109.01652)
15. Sanh, V., et al. (2022). *Multitask Prompted Training Enables Zero-Shot Task Generalization*. [arXiv:2110.08207](https://arxiv.org/abs/2110.08207)
16. Ouyang, L., et al. (2022). *Training Language Models to Follow Instructions with Human Feedback*. [arXiv:2203.02155](https://arxiv.org/abs/2203.02155)
17. Bai, Y., et al. (2022). *Constitutional AI: Harmlessness from AI Feedback*. [arXiv:2212.08073](https://arxiv.org/abs/2212.08073)
18. OpenAI. (2022). *Introducing ChatGPT*. [OpenAI](https://openai.com/index/chatgpt/)
19. Wang, Y., et al. (2023). *Self-Instruct: Aligning Language Models with Self-Generated Instructions*. [arXiv:2212.10560](https://arxiv.org/abs/2212.10560)
20. Zhou, C., et al. (2023). *LIMA: Less Is More for Alignment*. [arXiv:2305.11206](https://arxiv.org/abs/2305.11206)
21. Dettmers, T., et al. (2023). *QLoRA: Efficient Finetuning of Quantized LLMs*. [arXiv:2305.14314](https://arxiv.org/abs/2305.14314)
22. Rafailov, R., et al. (2023). *Direct Preference Optimization: Your Language Model is Secretly a Reward Model*. [arXiv:2305.18290](https://arxiv.org/abs/2305.18290)
23. Lightman, H., et al. (2023). *Let's Verify Step by Step*. [arXiv:2305.20050](https://arxiv.org/abs/2305.20050)
24. Schick, T., et al. (2023). *Toolformer: Language Models Can Teach Themselves to Use Tools*. [arXiv:2302.04761](https://arxiv.org/abs/2302.04761)
25. Gu, Y., et al. (2023). *MiniLLM: Knowledge Distillation of Large Language Models*. [arXiv:2306.08543](https://arxiv.org/abs/2306.08543)
26. Agarwal, R., et al. (2024). *On-Policy Distillation of Language Models: Learning from Self-Generated Mistakes*. ICLR 2024. [arXiv:2306.13649](https://arxiv.org/abs/2306.13649)
27. Ethayarajh, K., et al. (2024). *KTO: Model Alignment as Prospect Theoretic Optimization*. [arXiv:2402.01306](https://arxiv.org/abs/2402.01306)
28. Ahmadian, A., et al. (2024). *Back to Basics: Revisiting REINFORCE-Style Optimization for Learning from Human Feedback in LLMs*. ACL 2024. [arXiv:2402.14740](https://arxiv.org/abs/2402.14740) · [ACL Anthology](https://aclanthology.org/2024.acl-long.662/)
29. Shao, Z., et al. (2024). *DeepSeekMath: Pushing the Limits of Mathematical Reasoning in Open Language Models*. [arXiv:2402.03300](https://arxiv.org/abs/2402.03300)
30. Hong, J., et al. (2024). *ORPO: Monolithic Preference Optimization without Reference Model*. [arXiv:2403.07691](https://arxiv.org/abs/2403.07691)
31. Meng, Y., et al. (2024). *SimPO: Simple Preference Optimization with a Reference-Free Reward*. [arXiv:2405.14734](https://arxiv.org/abs/2405.14734)
32. Lambert, N., et al. (2024). *Tülu 3: Pushing Frontiers in Open Language Model Post-Training*. [arXiv:2411.15124](https://arxiv.org/abs/2411.15124)
33. OpenAI. (2024). *Learning to Reason with LLMs*. [OpenAI](https://openai.com/index/learning-to-reason-with-llms/)
34. Guo, D., et al. (2025). *DeepSeek-R1: Incentivizing Reasoning Capability in LLMs via Reinforcement Learning*. [arXiv:2501.12948](https://arxiv.org/abs/2501.12948)
35. Yu, Q., et al. (2025). *DAPO: An Open-Source LLM Reinforcement Learning System at Scale*. [arXiv:2503.14476](https://arxiv.org/abs/2503.14476)
36. Liu, Z., et al. (2025). *Understanding R1-Zero-Like Training: A Critical Perspective*. [arXiv:2503.20783](https://arxiv.org/abs/2503.20783)
37. Zheng, C., et al. (2025). *Group Sequence Policy Optimization (GSPO)*. [arXiv:2507.18071](https://arxiv.org/abs/2507.18071)
38. Fu, W., et al. (2025). *AReaL: A Large-Scale Asynchronous Reinforcement Learning System for Language Reasoning*. NeurIPS 2025. [arXiv:2505.24298](https://arxiv.org/abs/2505.24298) · [NeurIPS Proceedings](https://proceedings.neurips.cc/paper_files/paper/2025/hash/33c00862bfa29ac72ecf630a41e19352-Abstract-Conference.html)
39. Lu, K., et al. (2025-10-27). *On-Policy Distillation*. Thinking Machines Lab. [文章](https://thinkingmachines.ai/blog/on-policy-distillation/)
40. Zhang, G., et al. (2025). *The Landscape of Agentic Reinforcement Learning for LLMs: A Survey*. [arXiv:2509.02547](https://arxiv.org/abs/2509.02547)
41. Marek, M., & Ryabinin, M. (2026). *Score Centering Stabilizes Off-policy Reinforcement Learning*. [arXiv:2609.20807](https://arxiv.org/abs/2609.20807)
42. Bai, H., et al. (2026). *Regularized Score Centering*. [arXiv:2611.21791](https://arxiv.org/abs/2611.21791)
