# 后训练优化：发展历史与趋势（补充阅读）

> 本文是后训练优化专题的历史与趋势补充页，面向已经了解基本训练流程、希望建立领域全景的学习者。本文以关键研究问题和技术里程碑组织历史，不替代各机制页中的算法推导、代码练习和实验规范。
>
> **阅读关系：** 本文 `extension.md` 是补充阅读，不是专题主入口。请先阅读主文档 [history_future.md：大模型后训练技术演进全览](./history_future.md)，再使用本文深入了解理论基础、历史细节和前沿研究。
>
> **专题导航：** [主文档 history_future.md](./history_future.md) · [专题导读](./intro.md) · [后训练问题链](./walkthrough.md) · [术语表](./glossary.md) · [公式索引](./formula_reference.md)
>
> **阅读主线：** 后训练不是由新算法淘汰旧算法的线性过程，而是训练目标、监督信号、优化方法和执行系统共同演进。本文重点展开与课程主线直接相关的 SFT、TRPO/PPO、RLHF、DPO、RLOO、GRPO 和 RLVR；对偏好优化变体、蒸馏、Agentic RL 与异步系统按课程需要控制篇幅。

## 1. 后训练优化概述

### 1.1 从预训练到后训练

预训练通常通过 Next Token Prediction 学习语言分布、知识和通用表示。但预训练目标本身并不直接规定模型应如何遵循用户指令、表达偏好、验证答案或完成多步骤任务。

后训练（Post-training）是在预训练模型基础上，使用示范数据、偏好反馈、奖励信号或环境交互继续优化模型，使模型的通用能力转化为符合目标任务的行为。

```text
Pre-training
  学习语言分布、知识与通用表示
       |
       v
Post-training
  指令遵循、偏好对齐、推理能力、任务执行
       |
       v
Inference / Deployment
  在实际任务中使用模型能力
```

后训练不是单一算法，而是一组训练范式和工程方法。SFT、DPO、PPO、RLOO、GRPO 解决的问题并不相同，也不存在简单的线性替代关系。

后训练也不是解决模型失败的默认第一步。应先固定评测样本并复测失败，再比较提示工程、检索增强生成（RAG）和工具调用等非参数方案。只有当这些方案无法解决重复出现的问题，且已经具备可用的示范、偏好、奖励或教师反馈时，才进入参数更新。阶段准入的具体判断见[后训练问题链](./walkthrough.md#stage-selection)和[04 SFT 基线与升级条件](./04_end_to_end_experiment.md#sft-upgrade-conditions)。

### 1.2 后训练的四个分析维度

理解后训练时，需要区分训练目标、监督信号、训练路线和优化系统。课程将常见实践组织为监督微调、离线偏好、在线奖励和学生蒸馏四条路线。

| 维度 | 核心问题 | 典型内容 |
|---|---|---|
| 训练目标 | 希望模型学会什么？ | 指令遵循、偏好对齐、复杂推理、任务执行、学生能力迁移 |
| 监督信号 | 根据什么判断行为是否符合目标？ | 示范答案、人类/AI 偏好、ORM、PRM、Verifier、环境反馈、教师输出与教师分布 |
| 训练路线 | 训练数据和反馈如何进入模型？ | SFT、离线偏好优化、在线奖励优化、离线知识蒸馏、在策略蒸馏 |
| 优化与系统 | 如何更新模型并完成训练？ | DPO、PPO、RLOO、GRPO、PEFT、KD/GKD/OPD、轨迹管理与同步/异步 RL |

教师反馈不只包括教师生成的固定答案，也可以是教师在指定上下文下给出的下一 Token 概率分布。前者可以构成离线轨迹蒸馏，后者可以支持在策略蒸馏。学生蒸馏是一条独立训练分支，不要求先完成 DPO 或 GRPO。

这几个维度不能混为一谈。例如，Reasoning RL 描述训练目标，RLVR 描述奖励信号范式，GRPO 描述策略优化方法；GKD/OPD 则描述教师反馈如何作用于学生模型。它们可以组合，但不属于同一层级。

### 1.3 关键里程碑时间线

| 时间 | 里程碑 | 历史意义 |
|---|---|---|
| 1992 | REINFORCE | 建立经典 Monte Carlo Policy Gradient 方法，为后续无 Critic 的策略梯度估计提供基础 |
| 2001 | Natural Policy Gradient | 从策略分布几何理解更新方向 |
| 2015 | TRPO、GAE、Knowledge Distillation | 建立 Trust Region 策略更新、优势估计和教师—学生知识迁移的经典基础 |
| 2017 | PPO、人类偏好强化学习 | 简化保守策略更新，并从偏好中学习奖励 |
| 2019—2020 | 语言模型人类偏好微调 | 将偏好奖励和策略优化引入语言模型 |
| 2021—2022 | Instruction Tuning、InstructGPT、Constitutional AI | 建立指令微调和 RLHF 主流范式 |
| 2023 | DPO、Self-Instruct、PRM、Toolformer、GKD | 偏好优化简化，数据构造、过程监督、工具使用和在策略蒸馏发展 |
| 2024 | RLOO、GRPO、o1、GKD（ICLR） | 无 Critic 的多采样基线、组内相对优化和大规模推理强化学习受到关注 |
| 2025 | DeepSeek-R1、Dr.GRPO、DAPO、GSPO、Agentic RL 系统 | 可验证推理 RL、GRPO 改进和长时序 Agent 训练快速发展 |
| 2025—2026 | 异步 RL、Off-policy 校正、Training-Inference Mismatch | 训练系统效率与策略分布一致性成为重要问题；Score Centering 属于这一方向的前沿案例 |

时间线中的工作并非全部属于同一算法谱系。例如，Toolformer 是工具使用的重要前驱，并非完整 Agentic RL 算法；GKD 属于教师—学生训练路线；Score Centering 是策略梯度估计和训练稳定性方向的研究，不是新的后训练目标。

### 1.4 后训练技术全景

```text
                              Post-training
                                    |
       +----------------------------+-----------------------------+
       |                            |                             |
 Training Objective          Supervision Signal             Optimization
       |                            |                             |
  +----+-----+              +-------+--------+           +--------+---------+
  |    |     |              |       |        |           |        |         |
 SFT Preference Reasoning Demonstration Preference Verifier  Policy   PEFT   Distillation
       |     |              |       |        |           |                  |
   Agentic RL               ORM/PRM  Environment          |             Offline KD
                            Teacher Output/Distribution   |             GKD / OPD
                                                         |
                                               PPO / RLOO / GRPO
                                               DPO / Online DPO

                         Training Systems
                               |
                  Rollout / Version / Sync / Recovery
```

学生蒸馏分支从独立的学生初始化开始：离线 KD 使用固定教师轨迹，在策略蒸馏则让学生生成轨迹并接收教师分布反馈。它与偏好优化和在线奖励优化并列进入独立评测，不构成必须经过 DPO 或 GRPO 的后续阶段。

本文后续按历史演进展开，再在对应章节解释方法之间的连接。失败模式不单独编成算法史，而是放在相关方法之后说明。
---

## 2. 策略优化理论与人类偏好学习（2015—2020）

现代 LLM 强化学习后训练建立在两类基础之上：一类是策略梯度及其稳定更新方法，回答“如何更新策略”；另一类是从人类比较反馈中学习奖励信号的方法，回答“优化什么目标”。两条路线在后来的 RLHF 中汇合。

### 2.1 REINFORCE / Policy Gradient：直接优化策略

Williams 于 1992 年提出的 REINFORCE 是经典 Monte Carlo Policy Gradient 方法。它根据采样轨迹的回报调整策略概率，不要求单独训练 Value Model；但回报估计的方差可能较高，因此后续方法会引入基线或价值估计降低方差。

在强化学习中，策略 $\pi_\theta(a\mid s)$ 根据状态 $s$ 选择动作 $a$。策略梯度方法直接调整参数 $\theta$，使策略获得更高的期望回报：

$$
J(\theta)=\mathbb E_{\tau\sim\pi_\theta}[R(\tau)]
$$

其经典梯度形式可写为：

$$
\nabla_\theta J(\theta)=\mathbb E\left[\nabla_\theta\log\pi_\theta(a_t\mid s_t) A_t\right]
$$

其中 $A_t$ 是优势估计，用于衡量当前动作相对基准的价值。策略梯度提供了后续 PPO、GRPO 等算法的基本优化框架，但普通梯度更新并不保证策略分布每次只发生小幅变化。

### 2.2 Natural Policy Gradient：从参数空间转向策略分布几何

普通梯度在参数空间中衡量更新方向，但参数变化相同并不意味着策略分布变化相同。Natural Policy Gradient 使用 Fisher Information Matrix 描述策略分布的局部几何结构，以分布变化而非单纯参数距离衡量更新方向。

Kakade 于 2001 年系统提出 Natural Policy Gradient。该工作为后续 Trust Region 方法提供了重要理论背景。

### 2.3 TRPO：用 Trust Region 限制策略更新

Schulman 等人于 2015 年提出 Trust Region Policy Optimization（TRPO）。TRPO 将策略改进写成带 KL 散度约束的优化问题：

$$
\begin{aligned}
\max_\theta\quad &\mathbb E_t\left[
\frac{\pi_\theta(a_t\mid s_t)}{\pi_{\theta_{\rm old}}(a_t\mid s_t)}\hat A_t
\right]\\
\text{s.t.}\quad &\mathbb E_t\left[
D_{\rm KL}(\pi_{\theta_{\rm old}}(\cdot\mid s_t)\Vert\pi_\theta(\cdot\mid s_t))
\right]\leq\delta.
\end{aligned}
$$

这里的概率比衡量新旧策略对已采样动作的相对概率变化；KL 约束限制新旧策略分布的平均差异。TRPO 使用局部近似，将约束优化转化为可计算的更新步骤，典型实现涉及 Fisher 信息矩阵近似、共轭梯度和线搜索。

**为什么 Trust Region 重要？** 策略梯度给出局部改进方向，但一次过大的更新可能使新策略偏离采样数据所对应的策略，令局部近似失效，甚至导致性能骤降。Trust Region 的思想是限制每次策略更新的幅度，使优化过程更可控。

TRPO 的历史意义在于把“限制策略分布变化”明确写入策略优化问题，并建立了具有单调改进理论背景的框架。其工程代价是二阶近似、共轭梯度和线搜索增加了实现复杂度。

### 2.4 GAE：优势估计中的偏差—方差权衡

Generalized Advantage Estimation（GAE）由 Schulman 等人于 2015 年提出，用于构造优势估计。它对不同步长的 TD 残差进行指数加权：

$$
\hat A_t^{\rm GAE(\gamma,\lambda)}=
\sum_{l=0}^{\infty}(\gamma\lambda)^l\delta_{t+l},
\qquad
\delta_t=r_t+\gamma V(s_{t+1})-V(s_t).
$$

参数 $\lambda$ 控制估计中不同时间跨度的贡献，从而在偏差和方差之间权衡。GAE 不是 Trust Region 约束，而是优势估计方法；它后来成为 PPO 等 Actor-Critic 算法的常见组件。

### 2.5 PPO：以更简单的目标实现保守更新

Schulman 等人于 2017 年提出 Proximal Policy Optimization（PPO）。PPO 使用新旧策略概率比：

$$
r_t(\theta)=\frac{\pi_\theta(a_t\mid s_t)}{\pi_{\theta_{\rm old}}(a_t\mid s_t)}
$$

并提出 Clipped Surrogate Objective：

$$
L^{\rm CLIP}(\theta)=\mathbb E_t\left[
\min\left(r_t(\theta)\hat A_t,
\operatorname{clip}(r_t(\theta),1-\epsilon,1+\epsilon)\hat A_t\right)
\right].
$$

当优势为正时，目标不再持续奖励超出裁剪区间的概率比增长；当优势为负时，目标也限制概率比向不利方向变化。这样可以降低单次更新过大的风险，并允许对同一批采样数据执行多轮 Minibatch 优化。

PPO 相比 TRPO 更容易实现，不需要在每次更新中显式求解同样形式的 KL 约束优化，因此成为 LLM RLHF 的经典策略优化算法。

**需要准确区分：** PPO clipping 不等价于 TRPO 的严格 Trust Region 约束，也不保证更新后的平均 KL 必然小于某个固定阈值。实际训练通常仍会监控 KL，并可能使用 KL early stopping 或额外正则项。

### 2.6 Preference-based RL：从人类比较中学习奖励

传统强化学习通常假设环境能够直接给出奖励。但语言回答的有用性、真实性和表达质量难以完整写成规则。Preference-based RL 将问题转化为比较：让标注者判断两个候选回答中哪一个更好，再用比较数据学习奖励模型。

Christiano 等人于 2017 年提出从人类偏好学习奖励并优化策略的框架。其基本流程为：

```text
Policy 产生候选行为/回答
          |
          v
人类比较两个候选结果
          |
          v
Preference Dataset
          |
          v
Reward Model
          |
          v
Policy Optimization
```

在语言模型领域，Ziegler 等人于 2019 年研究了基于人类偏好的语言模型微调；Stiennon 等人于 2020 年将人类反馈强化学习用于摘要任务。这些工作把偏好学习与语言模型策略优化连接起来，为 InstructGPT 的 RLHF 流程铺平道路。

---

## 3. 从指令微调到偏好优化与教师蒸馏（2021—2025）

这一阶段，后训练从“让模型完成指定任务”发展到“让模型按照人类意图回答”。SFT 提供初始行为，RLHF 使用偏好信号进一步调整行为，DPO 则改变了偏好优化的训练路径。

### 3.1 SFT：让模型学习示范行为

Supervised Fine-Tuning（SFT）使用输入与目标输出组成的监督数据，继续训练预训练模型。对自回归语言模型，常见目标是对目标回答 Token 计算负对数似然：

$$
\mathcal L_{\rm SFT}(\theta)=
-\mathbb E_{(x,y)\sim\mathcal D}
\left[\sum_{t=1}^{|y|}\log\pi_\theta(y_t\mid x,y_{<t})\right].
$$

其中 $x$ 是输入，$y$ 是示范回答。实际训练中，通常通过 labels mask 只对需要学习的回答 Token 计算 Loss；Prompt、Padding 和多轮对话中各消息的 Mask 规则由数据模板及训练实现决定。

SFT 的核心作用是让模型模仿高质量示范，学习任务格式、回答风格、指令遵循和示范中呈现的解题行为。它是许多后训练流程的基础，但模型拟合示范数据并不等于掌握了示范之外的所有策略。

#### 3.1.1 Instruction Tuning：多任务指令微调

Instruction Tuning 将不同任务组织为自然语言指令、输入和目标输出，使模型学习根据指令切换任务行为。代表性工作包括：

- **FLAN（2021/2022）：** 通过多任务指令微调研究未见任务上的 Zero-shot 泛化。
- **T0（2021/2022）：** 通过统一 Prompt 格式开展多任务训练，研究提示式任务泛化。
- **FLAN-T5 / Flan Collection（2022）：** 扩大指令任务和数据集合的覆盖范围。

Instruction Tuning 是 SFT 的重要数据组织和训练应用形态，不是与 SFT 并列的独立优化算法。

#### 3.1.2 SFT 的常见变体与数据路线

| 变体 | 核心做法 | 主要作用 |
|---|---|---|
| Multi-task SFT | 混合多个任务的数据 | 扩大任务覆盖范围 |
| Conversation SFT | 使用多轮对话数据 | 学习上下文连续性和对话格式 |
| Chain-of-Thought SFT | 监督中间推理文本 | 让模型模仿给定推理示范 |
| Synthetic Data SFT | 使用模型生成并筛选的数据 | 扩展训练样本来源 |
| Rejection Sampling SFT | 生成多个候选并筛选高质量回答 | 将筛选结果转化为监督数据 |
| Knowledge Distillation | 使用教师模型输出训练学生模型 | 将教师模型行为迁移到学生模型 |

这些方法主要改变训练数据来源、组织方式或监督粒度，并不必然改变 SFT 的最大似然训练目标。

**数据工程是 SFT 的核心组成部分。** Self-Instruct 展示了模型生成指令数据的路线；LIMA 通过 1,000 条精心整理的样本研究高质量数据的作用。二者强调的不是“合成数据必然更好”或“数据越少越好”，而是数据生成、筛选、去重和质量控制会影响最终训练效果。

#### 3.1.3 SFT 的局限

SFT 优化的是示范答案的似然。训练数据没有覆盖的行为，模型未必能够可靠掌握；错误示范会把错误行为作为监督目标；数据分布过窄也可能限制模型的任务泛化。因此，SFT 的结果取决于示范数据的正确性、覆盖范围和分布设计，不能只看训练 Loss 是否下降。

### 3.2 PEFT：降低微调资源开销

Parameter-Efficient Fine-Tuning（PEFT）是一类参数高效微调方法。它减少需要更新的参数量或降低训练显存开销，但不定义新的监督信号。

**LoRA（2021）** 将权重更新表示为低秩矩阵：

$$
W'=W+\Delta W,\qquad \Delta W=BA,
$$

其中 $A$ 和 $B$ 是可训练的低秩矩阵，基础权重通常冻结。

**QLoRA（2023）** 将量化基础模型与 LoRA 结合，在冻结的低比特基础模型上训练 LoRA 参数，以降低显存占用。

PEFT 可以与 SFT、DPO 等目标结合。它回答“如何以更低资源成本更新模型”，而不是“模型应该学习什么”。其他 PEFT 方法还包括 Adapter、Prefix Tuning 和 Prompt Tuning，本专题只需了解其定位。

### 3.3 InstructGPT：形成经典 RLHF Pipeline

2022 年，Ouyang 等人发布 InstructGPT 研究，将 SFT、人类偏好建模和 PPO 组织为一套可复用的语言模型后训练流程。

```text
Pretrained GPT
      |
      v
Supervised Fine-Tuning
      |
      v
SFT Policy
      |
采样多个回答并收集人类比较
      |
      v
Preference Dataset
      |
      v
Reward Model
      |
      v
PPO Policy Optimization
      |
      v
Instruction-following Model
```

三个阶段承担不同作用：

1. **SFT：** 使用人工示范训练初始策略，使模型具备基本指令遵循能力。
2. **Reward Modeling：** 使用人类对回答的偏好比较训练奖励模型，拟合回答质量的相对偏好。
3. **PPO：** 使用奖励模型提供的分数优化策略，并通过 KL 惩罚限制策略偏离参考模型。

偏好模型通常使用 Bradley–Terry 形式描述成对偏好：

$$
P(y_w\succ y_l\mid x)=
\sigma\big(r_\phi(x,y_w)-r_\phi(x,y_l)\big),
$$

其中 $y_w$ 是偏好回答，$y_l$ 是非偏好回答，$r_\phi$ 是 Reward Model。

RLHF 的关键价值是把难以直接写成规则的回答质量转化为可学习的偏好奖励。其局限是 Reward Model 只是人类偏好的代理：模型可能在训练分布外预测不准，策略也可能利用奖励模型的漏洞获得高分，即 Reward Hacking。

**两个 KL 概念不能混淆：** TRPO 的 Trust Region 限制新旧策略之间的更新幅度；RLHF 中常见的 Reference KL Penalty 限制当前策略偏离参考模型。二者都使用 KL 散度，但约束对象、基准策略和训练目的不同。

### 3.4 RLAIF：使用 AI Feedback 扩展偏好监督

Constitutional AI（2022）展示了使用原则指导模型自我批评和修改，并利用 AI Feedback 构造偏好监督的路线。RLAIF 将反馈来源从人类标注扩展到 AI 评价，可以降低部分人工标注成本，但评价模型自身的偏差也可能进入训练信号。它是偏好反馈来源的扩展，不是对 RLHF 全部流程的简单替代。

### 3.5 DPO：直接从偏好数据优化策略

2023 年，Rafailov 等人提出 Direct Preference Optimization（DPO）。DPO 从带 KL 约束的奖励最大化目标出发，利用最优策略与奖励函数之间的关系，将奖励函数重参数化为策略与参考策略的对数概率比，进而得到直接使用偏好数据训练策略的目标。

DPO 的典型 Loss 为：

$$
\begin{aligned}
\mathcal L_{\rm DPO}(\theta)= -\mathbb E_{(x,y_w,y_l)}\log\sigma\Bigg(\beta\Big[&\log\frac{\pi_\theta(y_w\mid x)}{\pi_{\rm ref}(y_w\mid x)}\\
-&\log\frac{\pi_\theta(y_l\mid x)}{\pi_{\rm ref}(y_l\mid x)}\Big]\Bigg).
\end{aligned}
$$

其中 $y_w$ 是偏好回答，$y_l$ 是非偏好回答，$\pi_{\rm ref}$ 是参考策略，$\beta$ 控制偏好目标相对于参考策略的约束强度。

DPO 改变的是偏好优化的训练路径：标准 DPO 不需要单独训练 Reward Model，也不需要像 PPO-RLHF 那样执行在线策略采样和奖励优化；它直接利用离线偏好对更新策略。

DPO 并不意味着所有强化学习都可以被替代。标准 DPO 依赖已有偏好数据，没有 PPO 式的在线环境探索闭环。当任务需要通过执行、验证和新轨迹采样获得反馈时，在线 RL 仍然有价值。

### 3.6 DPO 之后的偏好优化分支

DPO 之后出现了多种偏好优化方法。它们调整偏好目标、反馈形式或参考模型依赖，不应被理解为一条依次替代的算法链。

| 方法 | 主要特点 | 简要定位 |
|---|---|---|
| IPO | 使用不同的偏好优化目标 | 研究 DPO 目标及其偏好间隔行为 |
| KTO | 使用单条样本的好坏反馈 | 借鉴 Prospect Theory 建模反馈效用；适用于只有点赞/点踩等单条正负信号、难以构造同提示偏好对的数据条件 |
| ORPO | 联合 SFT 与偏好优化 | 减少对独立参考模型的依赖 |
| SimPO | 使用长度归一化的序列对数概率构造隐式奖励 | 不依赖参考模型 |


### 3.7 从 Offline DPO 到 Online / Iterative DPO

标准 DPO 通常在固定偏好对上训练。策略更新后，模型生成分布会发生变化，旧偏好数据未必覆盖新策略暴露出的回答。Online / Iterative DPO 将偏好数据收集纳入循环：当前策略生成候选回答，人工或评价流程形成新偏好，再将通过身份、策略版本、新鲜度和评测隔离检查的偏好对送入下一轮 DPO。

在线化并没有改变 DPO 的基本偏好目标，而是改变了数据生成与管理方式。它可以缓解静态偏好数据与当前策略分布之间的错位，但会增加采样、反馈、版本管理、样本消费和独立评测成本。课程的 [51 Online DPO](../../02_PyTorch_Algorithms/51_Online_DPO.md)重点展示了固定反馈窗口、策略版本差、评测隔离和回滚判断。

### 3.8 从离线知识蒸馏到在策略蒸馏（GKD / OPD）

知识蒸馏使用教师模型向学生模型迁移行为或分布。离线 KD 通常让学生模仿教师预先生成的固定回答；学生推理时却会访问自己生成的前缀，训练轨迹与部署轨迹可能出现分布错位。这种前缀分布差异可能表现为 Exposure Bias：学生一旦偏离教师轨迹，后续访问的前缀就未必得到过充分监督。Agarwal 等人提出的 Generalized Knowledge Distillation（GKD）让学生也能在自己生成的轨迹上接受教师反馈：学生先采样回答，冻结教师再对学生访问的前缀提供下一 Token 分布，学生据此更新。GKD 可在固定轨迹与学生在策略轨迹之间选择，并允许使用不同分布散度。学生生成轨迹并接受教师反馈可以缓解训练—推理前缀错位，但不意味着所有 Exposure Bias 都会消失。

这条路线与 DPO、GRPO 不同：训练信号来自教师输出或教师分布，而不是偏好对或任务奖励。课程的 `DISTILL-OPD` 与 Part 02 · 88 从共同学生起点比较固定轨迹 KD 和在策略蒸馏，学生分支无需先完成 DPO 或 GRPO。

### 3.9 显存与系统开销也是方法演进的驱动力

后训练方法的选择不仅取决于目标函数，也受显存和执行成本约束。

| 训练路线 | 主要系统对象 | 成本变化与边界 |
|---|---|---|
| 全参数 SFT → LoRA / QLoRA | 基座权重、梯度、优化器状态、激活 | PEFT 减少可训练参数及相关优化器状态；QLoRA 进一步压缩冻结基座权重，但不消除前向计算和激活开销 |
| 经典 PPO-RLHF | Policy、Reference、Reward Model、Value / Critic 等逻辑角色 | 训练过程需要这些角色提供采样、参考约束、评分和价值估计；旧策略对数概率可以随轨迹保存，不必额外常驻完整旧策略模型。各角色是否同时驻留 GPU 取决于调度、卸载与缓存，不能简单将独立峰值相加 |
| Offline DPO | Policy 与 Reference，以及偏好对 | 标准 DPO 不需要独立 Reward Model、Critic 和在线 Rollout；Reference 仍参与偏好目标计算 |
| RLOO / GRPO | Policy、同提示多条 Rollout、奖励或 Verifier；按配置使用 Reference | 通过留一或组内基线省去独立 Critic，但仍需多样本生成和奖励计算 |

因此，系统成本解释了几条重要的工程取舍：全参数微调推动 PEFT 发展；离线 DPO 省去显式 Reward Model 和 Critic；RLOO / GRPO 通过多采样基线省去独立 Critic。它们节省的对象不同，也保留不同的计算需求。
---

## 4. 推理强化学习与可验证奖励（2023—2025）

这一阶段需要区分两个经常一起出现、但处于不同分类维度的概念：

- **Reasoning RL：** 训练目标是提升模型的复杂推理能力。
- **RLVR：** 使用可验证的任务结果构造强化学习奖励。

Reasoning RL 是能力目标，RLVR 是奖励信号范式。二者可以组合，但不是同义词，也不存在前后替代关系。

### 4.1 从结果监督到过程监督：ORM 与 PRM

Outcome Reward Model（ORM）评价最终答案或完整结果；Process Reward Model（PRM）对推理过程中的中间步骤提供反馈。

2023 年，Lightman 等人发布 *Let's Verify Step by Step*，研究结果监督和过程监督在数学推理任务中的差异，并构建 PRM800K 步骤级标注数据。

| 类型 | 评价对象 | 反馈粒度 |
|---|---|---|
| ORM | 最终答案或完整解答 | 结果级 |
| PRM | 推理过程中的中间步骤 | 步骤级 |

过程监督能够提供更细粒度的训练信号，但步骤标注成本高，步骤正确性的判断也可能存在歧义；模型还可能学会迎合过程奖励，而不是真正改善推理质量。

### 4.2 Reasoning RL：把复杂推理作为训练目标

Reasoning RL 关注如何通过强化学习提升模型解决数学、代码和复杂逻辑任务的能力。与单纯模仿固定推理示范的 SFT 不同，RL 允许模型采样不同解答轨迹，再根据奖励反馈调整策略。训练目标不再局限于复现某条示范，而是提高策略产生高回报解答的概率。

2024 年 OpenAI 发布 o1，公开展示了通过大规模强化学习训练复杂推理能力的路线，并强调训练计算量与推理阶段计算量的扩展潜力。公开材料支持其总体训练方向，但没有披露完整算法和训练配方，因此不应把未公开实现细节写成确定事实。

Reasoning RL 的研究问题包括：模型是否学到可泛化的推理策略、额外 RL 计算是否持续带来收益、训练提升是否只体现在固定题型，以及模型是否能够在分布外问题上保持推理质量。

### 4.3 RLVR：使用可验证结果构造奖励

Reinforcement Learning with Verifiable Rewards（RLVR）使用能够自动检查的任务结果提供奖励，而不完全依赖人类偏好或学习得到的 Reward Model。

常见验证方式包括：

- 数学题：检查最终答案，或使用符号/形式化工具验证结果。
- 编程题：运行测试用例，检查程序输出。
- 形式化证明：使用证明检查器验证证明结果。

典型流程：

```text
Question / Task
      |
      v
Policy Sampling
      |
      v
Candidate Responses
      |
      v
Verifier
      |
      v
Reward
      |
      v
Advantage Estimation
      |
      v
Policy Update
```

RLVR 的优势是奖励信号具有明确的可检查依据，可以降低对主观偏好标注的依赖。但它依赖 Verifier 的覆盖范围和正确性：验证器遗漏边界条件或存在漏洞时，模型可能优化验证器而不是任务本身。

**RLVR 不等于 Reasoning RL。** RLVR 可以用于数学、代码和其他可验证任务；Reasoning RL 也可以使用 ORM、PRM 或其他奖励模型。二者的交叉点是：使用可验证奖励训练模型的推理策略。

### 4.4 RLOO：从 REINFORCE 到留一基线

REINFORCE 使用采样回报构造策略梯度。为了降低方差，可以从回报中减去一个不依赖当前动作的基线。价值模型是构造基线的一种方式，但并不是唯一方式。

Ahmadian 等人于 2024 年在 LLM RLHF 场景中重新研究 REINFORCE-style Optimization，并讨论了 RLOO（REINFORCE Leave-One-Out）。对同一个提示采样 $K$ 条回答，令第 $i$ 条回答的奖励为 $R_i$，用其余 $K-1$ 条回答的平均奖励作为基线：

$$
b_{-i}=\frac{1}{K-1}\sum_{j\ne i}R_j,
\qquad
A_i=R_i-b_{-i}.
$$

留一基线不包含当前回答自己的奖励。在给定提示、其他样本条件下，它不依赖当前回答的动作，因此可以作为 REINFORCE 的基线；在相应采样条件下，它能够降低回报估计方差，而不需要单独训练 Critic / Value Model。

RLOO 与 GRPO 的共同点是：都使用同一提示下的多条回答构造相对基线。区别在于，RLOO 对每条回答使用排除自身后的奖励均值；常见 GRPO 则使用包含当前回答的组均值，并可进一步按组内标准差缩放优势。二者是共享“无独立 Critic 的组内比较”思路的不同估计方式，不应写成 GRPO 由 RLOO 直接推导而来。

省去 Critic 不代表没有系统成本。RLOO 仍需生成多条回答、计算奖励，并维护组身份和评分状态。课程的 [PT-RLOO](../../02_PyTorch_Algorithms/PT-RLOO_Leave_One_Out_Policy_Optimization.md)进一步展示了参考约束、留一优势和序列级裁剪目标。

### 4.5 DeepSeekMath：GRPO 将组内相对比较引入推理 RL

2024 年，DeepSeekMath 提出 Group Relative Policy Optimization（GRPO）。PPO 通常使用 Critic / Value Model 估计状态价值，并据此计算 Advantage。GRPO 对同一个问题采样一组回答，根据组内奖励的相对关系构造优势估计，不需要单独的 Critic 模型。

对同一个输入 $q$，采样 $G$ 个输出 $o_1,\ldots,o_G$，获得奖励 $r_1,\ldots,r_G$。一种常见的组内标准化优势形式为：

$$
\hat A_i=\frac{r_i-\operatorname{mean}(r_1,\ldots,r_G)}{\operatorname{std}(r_1,\ldots,r_G)}.
$$

GRPO 再结合策略概率比、裁剪目标和 KL 正则项更新策略。具体实现可能在奖励组合、标准差处理、Loss Reduction 和 KL 项上有所不同，复现时必须以论文或代码版本为准。

GRPO 的关键意义是减少 Critic 带来的模型和显存开销，并利用同一问题下多个候选回答的相对表现构造 Advantage。其局限也与组内信号有关：如果一组回答获得相同奖励，组内相对优势可能缺乏区分度；奖励尺度、组大小、长度归一化和 Loss Reduction 也会影响梯度贡献。

### 4.6 DeepSeek-R1-Zero 与 DeepSeek-R1

2025 年，DeepSeek-R1 展示了基于强化学习提升推理能力的代表性训练路线。

**R1-Zero：**

```text
Pretrained Base Model
        |
        v
Rule-based Verifiable Reward
        |
        v
GRPO
        |
        v
Reasoning RL
```

R1-Zero 直接在预训练基座模型上进行强化学习，不以 SFT 作为 RL 前置步骤。它不是从随机初始化开始训练，而是使用已经具备预训练能力的模型。

**R1：** R1 使用多阶段训练流程，包括冷启动数据、推理强化学习、拒绝采样、SFT 和后续强化学习等环节，以兼顾推理能力与通用行为质量。R1-Zero 与 R1 的对比说明：直接 RL 可以探索推理行为，但多阶段数据构造和监督训练仍然可以用于改善模型的可用性和行为分布。

DeepSeek-R1 还展示了将高质量推理轨迹蒸馏到较小模型的路线。蒸馏是能力迁移和数据构造的重要补充，不等同于 RL 本身。

### 4.7 GRPO 后续改进：Dr.GRPO、DAPO 与 GSPO

GRPO 并未解决推理 RL 的所有问题。后续工作围绕采样、长度偏差、策略更新粒度和训练稳定性展开改进。

| 方法 | 关注点 | 简要说明 |
|---|---|---|
| Dr.GRPO | 长度归一化等目标设计 | 分析 GRPO 目标中的偏差来源 |
| DAPO | 数据采样与训练目标 | 结合动态采样、Clip-Higher、Token-Level Loss 和长度奖励塑形等设计 |
| GSPO | 序列级策略更新 | 使用序列级重要性比率和裁剪，研究长序列训练稳定性 |

这些方法应作为 GRPO 后续改进路线介绍，不需要在本专题中展开全部推导。它们并不是 GRPO 的简单版本升级；不同组件针对不同失效模式，实际效果依赖任务、实现和训练配置。

### 4.8 对 Reasoning RL 能力增益的审慎理解

RLVR 的奖励可验证，不代表模型一定获得了新的、可泛化的推理能力。训练分数上升可能来自更有效地选择已有解题路径，也可能包含策略探索带来的能力变化。如何区分“重新分配已有答案的概率”和“获得新的推理能力”，仍是研究问题。

因此，评估 Reasoning RL 时不能只报告训练奖励或单一 Benchmark 分数，还应考察 Pass@1、Pass@K、题目难度分层、分布外泛化、推理轨迹质量和计算预算。关于 RLVR 是否突破基座模型能力边界，已有研究给出不同分析，不能把单一论文结论写成普遍定论。

---

## 5. Agentic RL 与后训练系统演进（2023—2026）

前面的推理 RL 通常围绕一个问题和一段回答展开。Agentic RL 将训练对象扩展到多轮交互：模型采取动作，环境返回观察，模型再根据新状态决定下一步行动。异步 RL 和 Off-policy 校正则主要解决规模化训练时的系统效率与数据一致性问题。

### 5.1 从 Tool Use 到 Agentic RL

Toolformer（2023）展示了模型学习何时调用工具、如何生成工具参数，以及如何利用工具返回结果的路线。它是工具使用研究的重要前驱，但不能直接等同于完整的 Agentic RL。

```text
Task
 |
v
Agent observes current state
 |
v
Agent selects action
 |
v
Tool / Environment executes action
 |
v
Environment returns observation
 |
+------> Agent continues
 |
v
Task completion / termination
 |
v
Reward and trajectory evaluation
 |
v
Policy update
```

与单轮推理任务相比，Agentic RL 的主要变化包括：状态会随工具调用和环境反馈变化；后续动作依赖此前动作及其结果；一次任务可能包含较长行动序列；奖励可能只在任务结束时出现，也可能分布在多个步骤中。

因此，Agentic RL 不只是给普通回答增加 Tool Calling Token，而是将训练问题扩展为多轮序列决策。其研究涉及环境设计、动作空间、状态表示、工具调用、轨迹采样和任务奖励。

### 5.2 长时序 Agent Learning 的稳定性问题

长时序任务带来新的算法问题：

1. **Credit Assignment：** 任务结束时获得的奖励，如何分配到此前多个动作？
2. **Sparse Reward：** 中间步骤缺少反馈时，策略如何判断哪些动作有价值？
3. **Exploration：** 模型如何探索不同工具调用顺序和任务策略？
4. **Trajectory Length：** 轨迹越长，采样、训练和显存管理成本越高。
5. **Policy Stability：** 长轨迹中少数高奖励样本可能对策略产生较大影响，如何控制更新幅度并维持训练稳定性？

这些问题说明，Agentic RL 不能只把单轮 GRPO 原样搬到多轮工具任务。动作之间存在状态依赖，奖励归因和采样分布也更加复杂。本教程不展开完整 Agentic RL 算法，但需要让学习者理解其稳定性挑战。

### 5.3 从同步 Rollout 到异步 RL

在同步 RL 中，系统通常先收集一个批次的 Rollout，再统一执行训练更新。不同任务轨迹长度不一致时，较慢的 Rollout 可能拖延整个批次，造成设备等待。

异步 RL 将 Rollout 与 Training 解耦，使采样和参数更新能够并行推进。AReaL 是代表性系统：Rollout Worker 持续生成数据，Training Worker 在收集到数据后更新模型；系统同时控制数据陈旧度，并采用相应策略优化机制处理旧策略样本。

异步执行提高资源利用率的同时，也会引入新的问题：

- **Policy Staleness：** Rollout 使用的策略版本可能落后于当前训练策略。
- **Off-policy Bias：** 采样分布与更新时策略分布不一致。
- **Importance Sampling：** 重要性权重可以校正部分分布差异，但权重方差、截断偏差和长序列乘积问题需要权衡。
- **Version Consistency：** 必须明确 Rollout 的模型版本、训练版本、数据归属和更新顺序。

AReaL 的 arXiv 版本报告最高 2.57 倍训练加速，NeurIPS 2025 正式论文摘要报告最高 2.77 倍。两者对应不同论文版本的报告口径；这些数字只适用于论文实验配置，不能直接推广到不同模型、硬件和任务。

### 5.4 后训练系统的正确性与效率

后训练系统不仅要追求 GPU 利用率，还必须保证训练数据和优化过程在语义上正确。

**实现正确性需要检查：**

- Log Probability 是否与实际采样策略一致？
- Importance Sampling Ratio 的分子和分母是否对应正确的策略版本？
- Padding、Mask 和 Loss Reduction 是否符合目标函数定义？
- Reward、Advantage 和 KL 是否按预期计算？
- 异步数据是否存在版本错配、重复消费或错误丢弃？

**执行效率需要检查：**

- Rollout 与 Training 是否存在长尾等待？
- GPU 是否被模型生成、奖励计算或数据传输阻塞？
- 长短轨迹是否造成负载不均衡？
- 是否能够重叠采样、验证和参数更新？
- 吞吐提升是否以过大的策略陈旧度为代价？

速度提升不能替代正确性验证。一个实现错误但吞吐很高的训练系统，不能视为有效的算法实现。

#### 前沿案例：Training-Inference Mismatch 与 Score Centering

训练引擎和推理引擎可能因数值精度、算子实现、采样路径等差异，对同一上下文计算出不同的 Token 概率。这类差异通常称为 Training-Inference Mismatch（TIM）。在在线 RL 中，模型 rollout 时实际使用的策略与训练阶段计算 Log Probability 的策略不一致，会使策略梯度估计出现系统性偏差。

Importance Sampling 可以校正行为策略与目标策略之间的分布差异，但在长序列或较大策略偏移下，重要性权重可能具有较高方差。2026 年的 Score Centering 研究从梯度估计角度分析训练—推理偏移引起的 Drift，并提出加性校正；后续 Regularized Score Centering（RSC）进一步加入反向 KL 正则，限制 Learner 与生成样本的 Behavior Policy 之间的偏离。

这类方法仍处于快速研究阶段。它们说明系统优化不能只关注吞吐：推理引擎的数值差异、策略版本和概率计算一致性都可能改变实际优化目标。Score Centering 与 RSC 不应被当作已经取代 Importance Sampling 的通用标准方法。

---

## 6. 未来趋势与开放问题

结合后训练的发展，本文重点关注三个方向：奖励可靠性、长时序 Agent Learning，以及兼顾正确性和效率的 RL 系统。

### 6.1 Reward Reliability：奖励信号是否可靠

强化学习优化的是奖励函数，而不是研究者心中未被形式化的真实目标。如果奖励不能准确代表任务目标，模型就可能学会利用奖励漏洞。

未来值得关注的问题包括：

- Verifier 是否覆盖任务的关键边界条件？
- ORM 和 PRM 是否存在系统性评价偏差？
- 多个奖励信号发生冲突时如何组合？
- 如何检测 Reward Hacking 和奖励过优化？
- 对开放式任务，如何构造可复现、可审计的评价机制？

核心问题是：**如何确保模型优化的奖励，确实对应我们希望模型完成的任务？**

### 6.2 Long-horizon Agent Learning：长时序任务中的学习与稳定性

Agent 任务可能包含大量连续动作，奖励可能延迟出现，早期动作还会改变后续可用状态。

未来值得关注的问题包括：

- 长轨迹中的 Credit Assignment。
- 稀疏奖励下的探索效率。
- 多轮交互中的策略稳定性和更新约束。
- 长短轨迹混合训练时的梯度贡献。
- 环境分布变化下的策略泛化。
- 多轮工具调用中的错误恢复与任务完成率。

核心问题是：**如何让模型在长时序环境中持续探索和学习，同时避免策略更新不稳定、错误累积和能力退化？**

### 6.3 Efficient and Correct RL Systems：兼顾实现正确性与执行效率

随着 Rollout 规模和轨迹长度增加，后训练系统的实现质量直接影响训练成本和实验结论。

未来值得关注的问题包括：

- Rollout 与 Training 的异步解耦。
- Policy Staleness 与 Off-policy Correction。
- Training-Inference Mismatch。
- 重要性采样权重的方差与偏差。
- 长短轨迹负载均衡。
- 奖励计算、数据传输和模型生成的流水线重叠。
- 分布式训练中的数据一致性和数值正确性。

核心问题是：**如何在保证算法语义和训练正确性的前提下，提高有效训练吞吐，而不是单纯提高硬件利用率？**

---

## 7. 与 LeetCode 教程的对应关系

本专题的历史脉络对应当前后训练专题的 Task 0–6、独立学生蒸馏分支和 Part 05 MiniMind 端到端项目。阅读历史后，可以直接进入对应课程正文、Notebook 和实验资产。

| 课程阶段 / 分支 | 对应历史脉络与核心技术 | 学习重点 | 课程正文入口 |
|---|---|---|---|
| **Task 0 · 目标诊断与阶段准入** | 预训练能力边界、提示工程、RAG、工具调用与后训练介入条件 | 先判断问题是否需要参数更新；确认重复失败和可用反馈，再选择后训练路线 | [后训练问题链：阶段选择](./walkthrough.md#stage-selection) · [04 SFT 基线与升级条件](./04_end_to_end_experiment.md#sft-upgrade-conditions) · [Part 02 · 33 后训练准入](../../02_PyTorch_Algorithms/33_Fine_Tuning_Readiness.md) |
| **Task 1 · 数据准备与监督目标** | SFT、Instruction Tuning、合成数据验证 | 理解数据来源、切分与去重；明确模板、标签 Mask、监督位置和 Token-level Loss | [01 SFT 数据与监督位置](./01_sft_data_and_loss.md) · [Part 02 · 32 数据契约与泄漏审计](../../02_PyTorch_Algorithms/32_Data_Engineering_for_SFT.md) · [Part 02 · 13 SFT 监督边界与损失](../../02_PyTorch_Algorithms/13_SFT_Training_Loop.md) · [扩展：PT-SYNTHETIC-DATA](../../02_PyTorch_Algorithms/PT-SYNTHETIC-DATA_Instruction_Generation_and_Verifier_Admission.md) |
| **Task 2 · 更新范围与参数高效适配** | PEFT、LoRA、QLoRA 与 LoRA 变体 | 选择可训练参数、目标模块、秩和量化方案；理解显存预算与有效更新 | [02 LoRA、PEFT 与训练对象](./02_lora_peft_design.md) · [03 训练控制](./03_training_control.md) · [Part 02 · 14 LoRA](../../02_PyTorch_Algorithms/14_LoRA_Tutorial.md) · [Part 02 · 31 LoRA 变体](../../02_PyTorch_Algorithms/31_LoRA_Variants_Theory.md) · [Part 02 · 26 QLoRA](../../02_PyTorch_Algorithms/26_QLoRA_and_4bit_Quantization.md) · [Part 02 · 65 QLoRA 选型](../../02_PyTorch_Algorithms/65_QLoRA_Selection_Project.md) |
| **Task 3 · 偏好数据与离线策略优化** | DPO、KTO、IPO / ORPO / SimPO 等偏好优化分支 | 区分成对偏好与单条二元反馈；理解参考策略、离线分布限制和独立评测 | [05 DPO、KTO 与离线反馈](./05_dpo_and_preference_optimization.md) · [Part 02 · 50 偏好数据与评测](../../02_PyTorch_Algorithms/50_Preference_Data_and_Evaluation.md) · [Part 02 · 17 DPO 损失](../../02_PyTorch_Algorithms/17_DPO_Loss_Tutorial.md) · [Part 02 · PT-KTO 二元反馈](../../02_PyTorch_Algorithms/PT-KTO_Binary_Feedback_Alignment.md) · [Part 02 · 84 离线 DPO 项目](../../02_PyTorch_Algorithms/84_DPO_Preference_Project.md) |
| **Task 4 · 奖励构造与在线策略更新** | Reward Model、ORM / PRM、PPO、RLOO、GRPO、RLVR | 理解奖励来源与可靠性；比较 Critic、留一基线和组内基线；分析 KL、采样和显存成本 | [06 奖励信号、PPO 与 RLHF](./06_rlhf_and_ppo_system_cost.md) · [07 GRPO / RLOO](./07_grpo_and_groupwise_alignment.md) · [Part 02 · PT-REWARD-SIGNAL](../../02_PyTorch_Algorithms/PT-REWARD-SIGNAL_Reward_Model_Value_and_Advantage.md) · [Part 02 · 16 PPO](../../02_PyTorch_Algorithms/16_RLHF_PPO_Memory.md) · [Part 02 · 18 GRPO](../../02_PyTorch_Algorithms/18_GRPO_Loss_Tutorial.md) · [扩展：PT-REWARD-MODEL](../../02_PyTorch_Algorithms/PT-REWARD-MODEL_Reward_Model_Training_and_Calibration.md) · [Part 02 · PT-RLOO](../../02_PyTorch_Algorithms/PT-RLOO_Leave_One_Out_Policy_Optimization.md) · [Part 02 · 85 GRPO / RLVR 项目](../../02_PyTorch_Algorithms/85_GRPO_Groupwise_Alignment_Project.md) |
| **Task 5 · 轨迹管理、在线执行与恢复** | Policy Freshness、轨迹生命周期、同步/异步 RL、Online DPO、Agentic RL 扩展 | 理解轨迹版本、奖励就绪、样本消费、权重同步、阶段耗时与执行恢复 | [08 轨迹生命周期与环境交互](./08_trajectory_lifecycle_and_environment_interaction.md) · [09 执行系统](./09_rl_execution_system_and_efficiency.md) · [Part 02 · PT-ROLLOUT-LIFECYCLE](../../02_PyTorch_Algorithms/PT-ROLLOUT-LIFECYCLE_Rollout_and_Policy_Freshness.md) · [Part 02 · PT-RL-SYSTEM](../../02_PyTorch_Algorithms/PT-RL-SYSTEM_Rollout_Training_and_Reward_System.md) · [PT-VERL-CUDA 单卡系统机制环境](./quickstart.md#pt-verl-cuda-quickstart) · [Part 02 · 51 Online DPO](../../02_PyTorch_Algorithms/51_Online_DPO.md) · [扩展：PT-AGENTIC-RL](../../02_PyTorch_Algorithms/PT-AGENTIC-RL_Environment_Trajectory_and_Credit_Assignment.md) |
| **独立分支 · 学生蒸馏** | Offline KD → On-Policy Distillation（GKD / OPD） | 比较固定教师轨迹与学生在策略采样；理解教师分布反馈、学生起点和质量—成本评测 | [PT-DISTILL-CUDA 单卡蒸馏环境](./quickstart.md#pt-distill-cuda-quickstart) · [DISTILL-OPD：在策略蒸馏与 GKD](../../02_PyTorch_Algorithms/DISTILL-OPD_On_Policy_Distillation_and_GKD.md) · [Part 02 · 88 蒸馏学生交付项目](../../02_PyTorch_Algorithms/88_Distilled_Student_Delivery_Project.md) |
| **Task 6 · 独立评测与采用决策** | 分布外泛化、能力回归、训练产物与端到端复现 | 冻结评测集和评分协议；区分训练指标与真实收益；决定采用、调整或回滚 | [10 独立评测、能力回归与采用决策](./10_evaluation_and_adoption_decision.md) · [Part 02 · 50 偏好数据与评测](../../02_PyTorch_Algorithms/50_Preference_Data_and_Evaluation.md) · [Part 02 · 86 生命周期与候选交接](../../02_PyTorch_Algorithms/86_DPO_Online_Benchmark.md) · [Part 05 · 02 MiniMind 后训练项目](../../05_Integrated_Projects_and_Decisions/02_Post_Training_Delivery/index.md) |


## 参考文献

### 策略优化理论与偏好学习

1. Williams, R. J. (1992). *Simple Statistical Gradient-Following Algorithms for Connectionist Reinforcement Learning*. [DOI](https://doi.org/10.1007/BF00992696)
2. Kakade, S. (2001). *A Natural Policy Gradient*. NeurIPS 2001. [论文页面](https://papers.nips.cc/paper/2001/hash/4b86abe48d358ecf194c56c69108433e-Abstract.html)
3. Schulman, J., et al. (2015). *Trust Region Policy Optimization*. [arXiv:1502.05477](https://arxiv.org/abs/1502.05477)
4. Schulman, J., et al. (2015). *High-Dimensional Continuous Control Using Generalized Advantage Estimation*. [arXiv:1506.02438](https://arxiv.org/abs/1506.02438)
5. Schulman, J., et al. (2017). *Proximal Policy Optimization Algorithms*. [arXiv:1707.06347](https://arxiv.org/abs/1707.06347)
6. Christiano, P. F., et al. (2017). *Deep Reinforcement Learning from Human Preferences*. [arXiv:1706.03741](https://arxiv.org/abs/1706.03741)
7. Ziegler, D. M., et al. (2019). *Fine-Tuning Language Models from Human Preferences*. [arXiv:1909.08593](https://arxiv.org/abs/1909.08593)
8. Stiennon, N., et al. (2020). *Learning to Summarize with Human Feedback*. [arXiv:2009.01325](https://arxiv.org/abs/2009.01325)
9. Ahmadian, A., et al. (2024). *Back to Basics: Revisiting REINFORCE-Style Optimization for Learning from Human Feedback in LLMs*. ACL 2024. [arXiv:2402.14740](https://arxiv.org/abs/2402.14740) · [ACL Anthology](https://aclanthology.org/2024.acl-long.662/)

### SFT、RLHF 与偏好优化

1. Hinton, G., Vinyals, O., & Dean, J. (2015). *Distilling the Knowledge in a Neural Network*. [arXiv:1503.02531](https://arxiv.org/abs/1503.02531)
2. Wei, J., et al. (2022). *Finetuned Language Models Are Zero-Shot Learners*. [arXiv:2109.01652](https://arxiv.org/abs/2109.01652)
3. Sanh, V., et al. (2022). *Multitask Prompted Training Enables Zero-Shot Task Generalization*. [arXiv:2110.08207](https://arxiv.org/abs/2110.08207)
4. Ouyang, L., et al. (2022). *Training Language Models to Follow Instructions with Human Feedback*. [arXiv:2203.02155](https://arxiv.org/abs/2203.02155)
5. Bai, Y., et al. (2022). *Constitutional AI: Harmlessness from AI Feedback*. [arXiv:2212.08073](https://arxiv.org/abs/2212.08073)
6. Wang, Y., et al. (2023). *Self-Instruct: Aligning Language Models with Self-Generated Instructions*. [arXiv:2212.10560](https://arxiv.org/abs/2212.10560)
7. Zhou, C., et al. (2023). *LIMA: Less Is More for Alignment*. [arXiv:2305.11206](https://arxiv.org/abs/2305.11206)
8. Rafailov, R., et al. (2023). *Direct Preference Optimization: Your Language Model is Secretly a Reward Model*. [arXiv:2305.18290](https://arxiv.org/abs/2305.18290)
9. Hu, E. J., et al. (2021). *LoRA: Low-Rank Adaptation of Large Language Models*. [arXiv:2106.09685](https://arxiv.org/abs/2106.09685)
10. Dettmers, T., et al. (2023). *QLoRA: Efficient Finetuning of Quantized LLMs*. [arXiv:2305.14314](https://arxiv.org/abs/2305.14314)
11. Agarwal, R., et al. (2024). *On-Policy Distillation of Language Models: Learning from Self-Generated Mistakes*. ICLR 2024. [arXiv:2306.13649](https://arxiv.org/abs/2306.13649)
12. Lightman, H., et al. (2023). *Let's Verify Step by Step*. [arXiv:2305.20050](https://arxiv.org/abs/2305.20050)
13. Azar, M. G., et al. (2023). *A General Theoretical Paradigm to Understand Learning from Human Preferences*. [arXiv:2310.12036](https://arxiv.org/abs/2310.12036)
14. Ethayarajh, K., et al. (2024). *KTO: Model Alignment as Prospect Theoretic Optimization*. [arXiv:2402.01306](https://arxiv.org/abs/2402.01306)
15. Hong, J., et al. (2024). *ORPO: Monolithic Preference Optimization without Reference Model*. [arXiv:2403.07691](https://arxiv.org/abs/2403.07691)
16. Meng, Y., et al. (2024). *SimPO: Simple Preference Optimization with a Reference-Free Reward*. [arXiv:2405.14734](https://arxiv.org/abs/2405.14734)

### 推理强化学习与可验证奖励

1. Shao, Z., et al. (2024). *DeepSeekMath: Pushing the Limits of Mathematical Reasoning in Open Language Models*. [arXiv:2402.03300](https://arxiv.org/abs/2402.03300)
2. OpenAI (2024). *Learning to Reason with LLMs*. [OpenAI](https://openai.com/index/learning-to-reason-with-llms/)
3. Guo, D., et al. (2025). *DeepSeek-R1: Incentivizing Reasoning Capability in LLMs via Reinforcement Learning*. [arXiv:2501.12948](https://arxiv.org/abs/2501.12948)
4. Yu, Q., et al. (2025). *DAPO: An Open-Source LLM Reinforcement Learning System at Scale*. [arXiv:2503.14476](https://arxiv.org/abs/2503.14476)
5. Liu, Z., et al. (2025). *Understanding R1-Zero-Like Training: A Critical Perspective*. COLM 2025. [arXiv:2503.20783](https://arxiv.org/abs/2503.20783)
6. Zheng, C., et al. (2025). *Group Sequence Policy Optimization (GSPO)*. [arXiv:2507.18071](https://arxiv.org/abs/2507.18071)

### Agentic RL 与训练系统

1. Schick, T., et al. (2023). *Toolformer: Language Models Can Teach Themselves to Use Tools*. [arXiv:2302.04761](https://arxiv.org/abs/2302.04761)
2. Fu, W., et al. (2025). *AReaL: A Large-Scale Asynchronous Reinforcement Learning System for Language Reasoning*. NeurIPS 2025. [arXiv:2505.24298](https://arxiv.org/abs/2505.24298) · [NeurIPS Proceedings](https://proceedings.neurips.cc/paper_files/paper/2025/hash/33c00862bfa29ac72ecf630a41e19352-Abstract-Conference.html)
3. Zhang, G., et al. (2025). *The Landscape of Agentic Reinforcement Learning for LLMs: A Survey*. [arXiv:2509.02547](https://arxiv.org/abs/2509.02547)
4. Marek, M. & Ryabinin, M. (2026). *Score Centering Stabilizes Off-policy Reinforcement Learning*. [arXiv:2609.20807](https://arxiv.org/abs/2609.20807)
5. Bai, H., et al. (2026). *Regularized Score Centering*. [arXiv:2611.21791](https://arxiv.org/abs/2611.21791)

> **版本与证据说明：** 本文按 2026-11-30 可获得的公开资料整理。2025—2026 年的异步 RL、Agentic RL 和 Score Centering 仍处于快速发展阶段；预印本结论应视为对应论文的研究结果，不应写成已形成普遍共识的定论。论文报告的性能数字只适用于其公开实验配置。正式引用时应优先使用会议正式版本或作者公开的最终论文版本。

---

## 返回主文档

本文补充展开了后训练的理论背景、历史节点和前沿问题。如需回到专题主线，请阅读 [history_future.md：大模型后训练技术演进全览](./history_future.md)。
