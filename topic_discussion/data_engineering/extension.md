# 数据工程与模型评测：发展历史与趋势

**数据工程决定把训练预算用在哪些样本和能力上，模型评测为训练取舍、版本发布和回归排查提供证据。** 本文用一例客服答错换货期限的故障，说明研发链路如何从「准备数据 → 训练 → 测试」扩展为「定义能力目标 → 阶段化供给数据与评测 → 上线验收 → 错误回流」。

客服案例和标注为「教学示例」的结果用于演示。

## 目录

- [一、数据工程与模型评测为什么贯穿模型研发](#一数据工程与模型评测为什么贯穿模型研发)
- [二、研发链路如何从单任务训练走向持续迭代](#二研发链路如何从单任务训练走向持续迭代)
  - [2.1 从人工特征和任务标注到自监督与阶段化训练](#21-从人工特征和任务标注到自监督与阶段化训练)
  - [2.2 数据工程与模型评测并行时间线](#22-数据工程与模型评测并行时间线)
- [三、数据工程如何分阶段构建模型能力](#三数据工程如何分阶段构建模型能力)
  - [3.1 先看三个阶段分别用什么数据](#31-先看三个阶段分别用什么数据)
  - [3.2 预训练如何扩大覆盖并控制语料质量](#32-预训练如何扩大覆盖并控制语料质量)
  - [3.3 中期训练如何调整数据配比与扩展上下文](#33-中期训练如何调整数据配比与扩展上下文)
  - [3.4 后训练如何用示范、比较和反馈改进回答](#34-后训练如何用示范比较和反馈改进回答)
- [四、模型评测如何从任务打分走向诊断与真实环境验收](#四模型评测如何从任务打分走向诊断与真实环境验收)
  - [4.1 从单任务指标到执行验证与多维评测](#41-从单任务指标到执行验证与多维评测)
  - [4.2 用人类偏好评估开放式回答并校准裁判](#42-用人类偏好评估开放式回答并校准裁判)
  - [4.3 通过防污染与分片分析识别虚高和退化](#43-通过防污染与分片分析识别虚高和退化)
  - [4.4 在真实软件仓库与终端环境中验收](#44-在真实软件仓库与终端环境中验收)
  - [4.5 持续维护题目、环境依赖与判分脚本](#45-持续维护题目环境依赖与判分脚本)
- [五、从能力目标到上线验收与数据回流](#五从能力目标到上线验收与数据回流)
  - [5.1 能力目标、阶段评测与上线验收如何衔接](#51-能力目标阶段评测与上线验收如何衔接)
  - [5.2 数据质量与评测可信度的八条工程原则](#52-数据质量与评测可信度的八条工程原则)
- [六、数据血缘、交互环境与持续评测的未来趋势](#六数据血缘交互环境与持续评测的未来趋势)
- [七、回到换货案例检验数据修正是否有效](#七回到换货案例检验数据修正是否有效)
- [参考文献](#参考文献)

---

## 一、数据工程与模型评测为什么贯穿模型研发

假设客服模型读到了现行手册，却给出了旧版答案。

```text
现行手册：自签收之日起，14 天内可申请换货。
用户：签收后第 10 天，还能申请换货吗？
模型：不可以，换货期限只有 7 天。
```

按现行手册，第 10 天**可以申请换货**。排查可以沿两条线展开：

- **数据工程**检查模型接触了哪些材料、读到哪个版本。旧版转载过多，或者从网页提取表格时把版本和期限错配，都值得核查。
- **模型评测**检查为什么这个错误没在上线前发现。题目应同时核对「能不能换」和「依据哪条规定」，并用留出的材料检验模型遇到新政策时能否作答。

重复内容确实会影响模型。Lee 等人在 C4 中找到一句重复超过六万次的文本。论文还报告，使用未去重数据训练的模型在无条件生成时，有超过 1% 的生成内容逐字复现了训练数据。

```mermaid
flowchart LR
    D["数据工程\n收集 · 清洗 · 去重 · 阶段化配比"] --> M["模型全生命周期训练\n预训练 → 中期训练 → 后训练"]
    M --> E["模型评测\n基准设计 · 多维判分 · 分片归因"]
    E -->|"暴露能力短板，定向补齐或重配语料"| D
    E -.->|"去污染红线：严防测试集混入训练语料"| D
```

---

## 二、研发链路如何从单任务训练走向持续迭代

传统监督任务通常围绕一套标注数据、一个训练目标和一组留出指标展开。通用模型需要覆盖更多任务，训练数据也随阶段和能力目标调整。评测因此逐步嵌入研发过程，用于选择数据配方、比较阶段检查点、验收关键场景，并把失败模式带回下一轮数据与评测设计。

### 2.1 从人工特征和任务标注到自监督与阶段化训练

- **传统机器学习用人工特征。** 先把原文变成「字数」「关键词」等特征，再用带标签的样本训练分类器。
- **监督深度学习用标注样本。** ImageNet 的图像分类和 SQuAD 的阅读理解都依赖人工标注，模型可以自己学习怎么从输入提取特征。
- **自监督学习从原文构造训练目标。** BERT 把部分词遮住让模型补全，GPT 根据前文预测后续词元。网页、书籍与代码由此能直接提供大量训练材料。

> **教学示例：同一句售后文本如何变成训练样本？**
>
> **原始无标注文本**：`自签收之日起，14天内可凭订单号申请换货。`
>
> | 时代范式 | 喂给模型的输入（Input） | 监督信号 / 目标输出（Target） | 瓶颈与处理效果 |
> | :--- | :--- | :--- | :--- |
> | **传统 ML** | 手工特征向量 `[含数字=1, 含"换货"=1, 字数=21]` | 人工分类标签：`售后政策类` | 丢光语序与条件逻辑，换任务需重做特征 |
> | **监督 DL** | 原文 + 人工出题：`签收几天内可以换货？` | 人工框选答案区间：`14天` | 效果好，但人工标 1 条才学 1 条，成本高昂 |
> | **LLM 自监督** | 自动截断前半句：`自签收之日起，14天内可凭订单号申请` | 原文后续的词元，由分词器决定切分方式 | 可直接从原文构造训练目标，仍需筛选语料 |

随着训练目标增多，一些模型开始按阶段调整数据。下图概括「预训练 → 中期训练 → 后训练」的分工。第三章用公开数据集具体说明。

```mermaid
flowchart LR
    subgraph ERA["三次底层范式跃迁"]
        direction TB
        ML["传统 ML 时代\n小规模表格 + 人工特征工程"] --> DL["监督 DL 时代\n大规模人工精标 (ImageNet / SQuAD)\n专才模型 · 卡在标注成本"] --> LLM["大模型 LLM 时代\n自监督学习 + 全生命周期数据工程\n通才模型 · 跨任务与真实环境评测"]
    end

    subgraph STAGES["现代大模型『三阶段』数据漏斗（体量逐级浓缩，质量密度逐级跃升）"]
        direction TB
        S1["1. 预训练 (Pre-training)\n数万亿 ~ 十余万亿词元\n洗净全网语料，筑牢语言规律与广泛世界常识"] --> S2["2. 中期训练 (Mid-training)\n数百亿 ~ 数千亿高纯度词元\n集中注入数理推理、高质代码、合成教材与超长文档"] --> S3["3. 后训练 (Post-training)\n数千 ~ 数百万条精标或可验证任务\nSFT 指令遵循 → 偏好对齐 (RLHF/DPO) → 可验证强化学习 (RLVR)"]
    end

    LLM --> STAGES
```

### 2.2 数据工程与模型评测并行时间线

| 时期 | 阶段特征 | 数据工程代表突破（解决「吃什么、怎么配」） | 模型评测代表突破（解决「怎么考、怎么信」） |
| :--- | :--- | :--- | :--- |
| **2009–2017** | **ML → 监督 DL** | **ImageNet**、**SQuAD** 开启大规模人工精标时代，但受困于标注成本与专才壁垒 | 单任务独立测试集与专用表面指标（准确率、BLEU、F1） |
| **2018–2019** | **自监督预训练破局** | **BERT** 掩码填空；**WebText** 社区点赞筛网页；**T5 / C4** 规则清洗与早期消融 | **GLUE** 与 **SuperGLUE** 建立综合榜，首次展现基准快速饱和循环 |
| **2020–2021** | **规模化、去重与审计** | **GPT-3** 分类器打分与加权采样；**Scaling Laws**；**The Pile**；**C4 误删审计**；**Lee 去重** 降 10 倍背诵 | **MMLU** 57 学科知识测试；**HumanEval** 单元测试与 `pass@k`；**GSM8K**；**Dynabench** |
| **2022** | **算力配比与偏好对齐** | **Chinchilla** 1:20 等比扩展；**InstructGPT** 示范与偏好三步曲；**Self-Instruct**；**数据墙预警** | **BIG-bench** 200+ 任务探涌现；**HELM** 同场景 7 维全面体检 |
| **2023** | **纯网页正名与精标教材** | **RefinedWeb** 纯网页正名；**DoReMi** 自动配比；**LIMA** 千条精标；**Phi-1** 合成教材；**模型坍缩** | **MT-Bench** 大模型裁判与三大偏差；**SWE-bench** 仓库修 Bug；**GPQA**；**C-Eval** / **CMMLU** |
| **2024** | **开放消融、超训与退火** | **Dolma**；**FineWeb-Edu** 打分蒸馏；**DCLM** 竞赛台；**Nemotron-CC** 忠实改写；**Llama 3 / Qwen2.5 / DeepSeek-V3** 超训与退火 | **Chatbot Arena** 众包盲测体系化；**LiveCodeBench** 按时间戳滚动收题抗污染 |
| **2025–2026** | **千语适配、全透明与环境验收** | **FineWeb2** 千种语言自适应清洗；**OLMo 3** 公开「预训练 → 中期退火 → 长文本 → RLVR」全阶段数据与权重 | **Humanity's Last Exam**；**Terminal-Bench 2.0** 真实终端任务评测；**Benchmarks as Software** 治理评测维护债 |

---

## 三、数据工程如何分阶段构建模型能力

### 3.1 先看三个阶段分别用什么数据

用 **Olmo 3 7B** 和由它继续训练的 **Olmo 3 7B Think** 对照三个阶段。词元是模型处理文本的单位，一条对话样本通常包含多个词元。

| 阶段 | 公开数据集与规模 | 用什么材料练什么 | 样本示例 |
| --- | --- | --- | --- |
| **预训练** | [**Dolma 3 Mix**](https://huggingface.co/datasets/allenai/dolma3_mix-6T-1025-7B)，约 **5.93 万亿词元**。 | 网页、论文、代码等大量文档。模型练习根据前文预测接下来的词元。 | 网页正文写着「练习册每套 20 元，本周购物满 50 元减 5 元」。 |
| **中期训练** | [**Dolma 3 Dolmino Mix**](https://huggingface.co/datasets/allenai/dolma3_dolmino_mix-100B-1025)，训练用了 **1000 亿词元** | 保留部分精选网页与论文，提高数学、代码和问答等材料的占比，让模型集中练特定能力。 | 带讲解的例题写着「三套原价 60 元，达到满减门槛，所以付 55 元」。 |
| **后训练** | [**Dolci-Think-SFT-7B**](https://huggingface.co/datasets/allenai/Dolci-Think-SFT-7B)，约 **227 万条**样本。这里列的是后训练中的示范数据。 | 用户指令与助手示范回答，让模型练习怎么完成用户交代的任务。 | 用户附上价格、数量和满减规则，并要求「只回复实付金额」。示范回答是「55 元」。 |

最后一列为教学示例。中期训练可以把问答与网页混在一起作续写材料。监督微调会明确标出用户消息和助手回答，重点学习回答部分。

### 3.2 预训练如何扩大覆盖并控制语料质量

预训练常用网页、代码和论文。拿一批网页来说，先从广告和菜单中提取正文，再合并重复转载，最后决定不同来源各用多少。过滤太严，可能把有用的政策表格一起删掉。去重太宽，也可能漏掉重要的版本更新。

#### 网页抽取与过滤 从启发式规则到质量打分

一张网页通常同时含有正文、广告和导航。处理时先要**提取正文并保留结构**，再决定**这份内容值不值得保留**。

- **用规则筛选。** WebText 用 Reddit 链接的社区反馈选网页。C4 则直接清洗网页，用句末标点等规则筛选文本。规则简单、容易大规模执行，但如果按普通句子来筛，代码、公式和表格行也可能一起被删掉。对 C4 的审计还发现，关键词过滤影响了部分少数群体相关内容的保留。
- **让模型辅助判断质量。** GPT-3 用分类器给网页打分，RefinedWeb 把正文提取作为处理环节之一。FineWeb-Edu 先请大模型评估一批网页的教育价值，再用这些评分训练一个小模型去筛更多网页。DCLM 提供了对比数据处理方法的平台，FineWeb2 则研究了如何把数据处理扩展到更多语言。

拿换货政策表举例，如果抽取后的文本只剩「旧版 新版 7 天 14 天」，版本与期限的对应就丢了。保留为「旧版 7 天，新版 14 天」，后续筛选才有完整内容可判断。试用新规则时，留下的和删掉的都抽一些看，就能发现这类误删。

#### 多粒度去重 保留关键版本差异

**精确去重**识别内容完全相同的文档。转载只要改了标点或加了署名，就可能逃过检查。**近似去重**用 MinHash 等方法估计文档的重合程度，另外也可检查跨文档重复出现的大段文字。Lee 等人的实验中，去重后模型逐字复现训练文本的频率降至约十分之一。

| 四条教学样本 | 内容 |
| --- | --- |
| D1 | 2024 年版，签收后 7 天内可申请换货 |
| D2 | D1 的转载，只改了标点并增加署名 |
| D3 | 2025 年版，换货期限改为 14 天 |
| D4 | 生鲜破损包赔，适用另一套规则 |

精确去重会漏掉 D2。近似去重若只看文字重合度，也可能把 D3 当成旧版的副本。实际处理可以合并 D1 和 D2，并依据版本、生效日期和关键条款保留 D3、D4。

#### 算力预算与数据配比 从训练最优到兼顾推理成本

固定算力时，扩大模型和增加训练数据会争用同一笔预算。早期 Scaling Laws 更偏向扩大参数。Chinchilla 则展示了另一种分配方式：在论文的实验条件下，700 亿参数配 1.4 万亿词元，表现超过了参数更多、训练词元更少的 Gopher。

部署时还要考虑每次回答的开销。小模型可以在训练期多读一些数据，以争取在较低的推理成本下达到所需能力。Llama 3 提供了这类训练的实例，Qwen2.5 与 DeepSeek-V3 也报告了万亿级的训练词元规模。至于各来源怎么混合，GPT-3 对不同来源赋予不同采样权重，DoReMi 则先用小模型试出数据权重，再用于更大的模型。

```mermaid
flowchart TB
    B["同一笔研发预算，参数与词元怎么配？"] --> K["早期规模定律\n预算增长时更偏向扩大参数"]
    B --> C["Chinchilla\n给定训练预算，增加参数也增加词元\n论文实例：70B 参数与 1.4T 词元"]
    B --> O["同时考虑部署成本\n在训练期增加词元，以提升较小模型的能力"]
```

#### 数据供给与合成语料 基于真实来源改写

随着训练规模扩大，可用的人类文本会成为约束。Villalobos 等人的论文给出了基于增长假设的估计。Shumailov 等人发现，在反复用上一代模型生成的样本替代原有数据时，低频信息可能逐代丢失，这种现象被称为**模型坍缩**。

一种做法是让模型在真实材料的基础上改写。例如，一篇排版杂乱的论坛帖记录了「故障只在多个加载进程并行时出现」。整理时可以去掉无关跟帖，保留触发条件和原帖记录的解决过程。Nemotron-CC 实验把这类合成改写纳入预训练数据。评估改写质量时，可以对照原文查它有没有添上未经证实的原因或解决方案。

---

### 3.3 中期训练如何调整数据配比与扩展上下文

预训练用大量材料建立基础能力。到了中期训练，可以从已有的模型接着练，让它更常读到数学解题、代码讲解和知识问答，同时保留一部分通用网页和论文。这里的**数据配比**，就是每类材料在这一轮训练中占多少。训练后段有时会同时逐步减小每一步更新模型参数的幅度，这叫**学习率退火**。

- **让代码带上解释。** 例如，二分查找的代码写了 `left <= right`，讲解可以补一句：左右边界相等时还剩一个位置要检查，写成 `left < right` 就会漏掉它。Phi-1 研究展示了用精选代码和合成教材训练小模型的做法。
- **专门练习长文档。** 读一张售后公告，和在一份几十页的合同里把正文与附录的条款对照起来，需要的材料长度不同。Olmo 3 在中期训练之后还用 **Dolma 3 Longmino Mix** 做了单独的长文档训练，把长篇科学 PDF 与较短的中期数据混在一起。

数据配比的取舍可以通过评测看出来。Olmo 3 论文表 7 对比了同为 1000 亿词元的中期训练方案。偏重数学与代码的方案，数学得分为 **60.8**、通用问答得分为 **65.9**。最终采用的配比，这两项分别是 **57.3** 和 **73.1**。如果产品既要解题又要回答日常问题，就需要把两项成绩一起看。

### 3.4 后训练如何用示范、比较和反馈改进回答

基座模型能续写文本。后训练可以用更明确的练习，引导模型直接回应用户、遵守要求，并在有标准答案的任务上提高正确率。Olmo 3 Think 公开了以下三种做法分别使用的数据。

| 训练方式 | 一条数据通常有什么 | 用购物题怎么练 |
| --- | --- | --- |
| **看示范（SFT，监督微调）** | 用户问题和一份示范回答。[Dolci-Think-SFT-7B](https://huggingface.co/datasets/allenai/Dolci-Think-SFT-7B) | 「每套 20 元，买 3 套，满 50 减 5，实付多少？」示范回答写出「原价 60 元，符合满减条件，实付 55 元」。 |
| **比回答（DPO，直接偏好优化）** | 同一个问题和两份标明优劣的回答。[Dolci-Think-DPO-7B](https://huggingface.co/datasets/allenai/Dolci-Think-DPO-7B) | 将正确应用满减的回答标为优选，将只算出 60 元、漏掉满减的回答标为劣选。 |
| **做题后自动检查（RLVR，基于可验证奖励的强化学习）** | 对这类算术题，有题目和用于判分的标准答案。[Dolci-Think-RL-7B](https://huggingface.co/datasets/allenai/Dolci-Think-RL-7B) | 模型先自己算，再由程序检查实付金额是否为 55 元。代码题也可以运行测试来判分。 |

换回客服场景，示范可以教模型先给结论再解释，偏好对可以区分「按条款回答」和「漏掉例外」，明确的业务规则可以用来自动检查结果。想追溯这些方法的来源，可以看 InstructGPT 的人类示范与反馈、Self-Instruct 的模型生成指令，以及 LIMA 的少量精选示范。GSM8K 的原论文还用数学应用题研究了如何训练验证器给解答计分。

---

## 四、模型评测如何从任务打分走向诊断与真实环境验收

训练样本用来更新模型，评测样本用来检验模型。拿购物题来说，训练时可以给模型看满减的解题示范，评测时则另外准备新商品、新门槛和恰好满 50 元等边界情况。用独立题目按同一套规则给不同版本打分，才便于判断换了数据以后哪些能力变好了。

### 4.1 从单任务指标到执行验证与多维评测

早期常按任务分别打分，例如分类题用准确率。后来，GLUE 和 SuperGLUE 把多个语言理解任务放到一起，MMLU、C-Eval、CMMLU 和 BIG-bench 则扩大了所测的学科和任务范围。

题目变多之后，怎么判分也需要随任务调整。写代码时，同一个功能可以有多种写法。HumanEval 用测试代码检查能否得到正确结果，并用 `pass@k` 衡量给模型 `k` 次作答机会时，至少有一次通过测试的概率。HELM 则在同一场景里同时考虑多项指标，例如答得准不准、换种问法是否稳定、运行开销有多大。

> **教学示例：执行测试怎样找出代码的边界错误？**
>
> **题目**：实现 `is_within_exchange_days(days)`，签收 `14` 天内（含第 14 天，且天数非负）返回 `True`，否则返回 `False`。
>
> **参考条件**为 `0 <= days <= 14`。
>
> ```python
> # 候选甲：写法不同，0、10、14、15、-1 都通过测试。
> def is_within_exchange_days(d):
>     if d < 0 or d > 14:
>         return False
>     return True
>
> # 候选乙：写法相近，但第 14 天返回 False，未通过测试。
> def is_within_exchange_days(days): return 0 <= days < 14
> ```

### 4.2 用人类偏好评估开放式回答并校准裁判

开放式回答往往有多种写法。Chatbot Arena 让人匿名比较两个模型的回答。MT-Bench 研究了用大模型作为裁判的做法，也观察到裁判可能偏爱某个位置、偏爱较长的回答，或偏爱自己的输出。

**教学示例。** 第 10 天申请换货时，回答 A 简单说明「可以，仍在 14 天内」，回答 B 语气客气却用了 7 天的旧规则。先按手册核对结论和依据，再让裁判分别按 A 在前、B 在前的顺序评分。若交换顺序后结果不同，标记待人工复核。

### 4.3 通过防污染与分片分析识别虚高和退化

公开基准可能被收进训练语料，形成**评测污染**。即使训练与测试已隔离，总体平均分也可能掩盖关键业务场景的退化。

1. **隔离训练与评测。** GPQA 和 Humanity’s Last Exam 扩展了高难度问题的覆盖。LiveCodeBench 按题目发布时间持续收录新题，Dynabench 则探索由人与模型互动收集新样本。自建评测时，可把同一来源的原文、转载、改写与衍生题归为一组，同组一起留出。
2. **按关键场景报告成绩。** 总分之外，分别列出各场景的题量和正确率。还可以改写问法检验稳定性，或只换手册版本检验模型是否跟着新证据改答案。

> **教学示例：总分上涨为什么会掩盖关键场景退步？**
>
> 假设锁死模型规模与总词元预算，对比「保留重复语料」与「过宽模糊去重后补齐通用语料」两版模型在 70 道封存题上的得分：
>
> | 评测范围 | 题量 | 方案甲：保留重复 | 方案乙：过宽模糊去重 + 补齐 | 账面变化与真相诊断 |
> | :--- | :---: | :---: | :---: | :--- |
> | **全部留出题目（总平均分）** | 70 题 | 54 / 70 (`77.1%`) | **55 / 70 (`78.6%`)** | 📈 **总分涨了 1 题**（看似去重有效！） |
> | └─ 常规与历史通用条款题 | 50 题 | 45 / 50 (`90.0%`) | 49 / 50 (`98.0%`) | 常规题多答对 4 道 |
> | └─ **现行新版政策题（线上核心分片）** | **20 题** | **9 / 20 (`45.0%`)** | **6 / 20 (`30.0%`)** | 🚨 **核心场景暴跌 3 题**（可优先检查新版手册是否被误删） |

### 4.4 在真实软件仓库与终端环境中验收

SWE-bench 从真实 Python 仓库中选出 2294 个问题，要求模型给出补丁，用测试验证改动。Terminal-Bench 2.0 则提供 89 个终端任务，由各自的运行环境和测试来验证任务是否完成。

### 4.5 持续维护题目、环境依赖与判分脚本

同一道题若让多个模型持续失分，也应检查题目和判分器。Terminal-Bench 2.1 的研究在 2.0 中发现约三成任务存在值得修复的问题。论文报告修复后评测准确率提高超过 10 个百分点。

> **教学示例。** 任务只要求把失败订单数写进报表。程序写了 `1284` 加换行，判分器却要求文件完全等于 `1,284`。若任务未规定数字格式，判分器可以读取数值再比对。为判分器也准备正确、错误和边界样例，改题时一起复测。

```mermaid
flowchart LR
    E1["单任务静态指标\nBLEU · F1 · Top-5"] --> E2["跨学科基准与执行验证\nGLUE → MMLU / C-Eval\nHumanEval (pass@k) · HELM 七维体检"] --> E3["开放盲测与动态防污染\nChatbot Arena · MT-Bench 裁判校准\nGPQA · LiveCodeBench 时间戳新题"] --> E4["真实环境验收与基准维护\nSWE-bench · Terminal-Bench 终端轨迹\n持续审计修复『评测维护债』"]
```

---

## 五、从能力目标到上线验收与数据回流

### 5.1 能力目标、阶段评测与上线验收如何衔接

1. **训练前定义目标**。明确要改善的场景、成功标准和可接受的退化范围。隔离评测文档簇，为训练过程保留开发集，为发布决策保留独立验收集。
2. **训练中评估阶段产出**。用针对性的评测比较预训练、中期训练和后训练检查点。比较不同数据配方时，尽量控制训练预算与评测配置。
3. **发布前验收关键场景**。锁定推理配置，对照基线检查核心分片、边界条件和实际任务完成情况。
4. **上线后回流失败案例**。先定位问题来自数据覆盖、模型行为、上下文还是判分，再决定修哪里。修正后的版本用独立留出样本做回归验收。

```mermaid
flowchart TB
    subgraph DATA_PIPE["数据工程流水线（按训练生命周期分层供给）"]
        direction LR
        P1["1. 采集与保结构抽取\n网页 WARC (trafilatura) · 代码 · PDF\n保住表格键值、代码块与公式行关系"] --> P2["2. 分语种过滤与细粒度去重\n按语种自适应阈值 (FineWeb2)\nMinHash + 子串去重 + 被删样本抽检"] --> P3["3. 模型打分蒸馏、忠实改写与去污染\n轻量教育/推理价值打分器分级\n残帖忠实改写 + 剔除评测集同簇文本"] --> P4["4. 三阶段分层投喂\n预训练：十万亿通用底盘\n中期退火：高纯度代码/数学/长文档\n后训练：SFT → 偏好对 → RLVR 沙箱"]
    end

    subgraph EVAL_PIPE["模型评测流水线（层层防虚高与细粒度归因）"]
        direction LR
        E1["1. 按『文档簇』隔离切分\n原件、转载、改写及衍生题整组打包\n严分开发集 (Dev) 与一次性封存集 (Test)"] --> E2["2. 锁定统一推理与环境契约\n固定提示模板、解码温度、\n最大输出长度与沙箱工具权限"] --> E3["3. 多路客观判分与裁判纠偏\n单元测试 / 结论+依据双判分 /\n双序交换+事实锚定的大模型裁判"] --> E4["4. 核心分片拆解与探针诊断\n拒看单一均分，紧盯高优分片涨跌\n跑同义改写(鲁棒)与反事实换证据(忠实度)"]
    end

    DATA_PIPE -->|"输出各阶段检查点模型"| EVAL_PIPE
    EVAL_PIPE -->|"定位短板分片 → 定向回流中期退火或后训练数据\n定期审计考卷自身漏洞，轮换新封存验收集"| DATA_PIPE
```

### 5.2 数据质量与评测可信度的八条工程原则

1. **按阶段选材料。** 预训练覆盖广，中期训练调整配比，后训练用示范与反馈改进回答。
2. **同时抽检保留和删除的样本。** 检查过滤与去重是否误删表格、少量语言样本或新版条款。
3. **每次只改一个因素。** 比较数据方案时固定模型结构、词元预算和评测配置。
4. **核对合成内容。** 对照原文查事实，可验证的任务用测试或标准答案检查。
5. **同源题目整组划分。** 开发时用开发集调参，最终验收使用独立测试集。
6. **分别报告关键场景。** 对需要依据的问答同时检查结论和依据。
7. **校准自动裁判。** 与人工盲评比较，并交换候选答案的顺序。
8. **持续维护评测。** 补充新题，检查环境、预算和判分规则的变更。

---

## 六、数据血缘、交互环境与持续评测的未来趋势

1. **数据来源可以追溯。** 将原始记录、处理版本与模型检查点对应起来，方便复查是哪次数据变更影响了评测。
2. **清洗规则按语言和资料类型调整。** FineWeb2 展示了如何把处理方法扩展到更多语言。图表、扫描件和代码也各有需要保留的结构。
3. **交互任务给训练与评测提供反馈。** 代码测试、工具返回和最终文件都能成为判断任务是否完成的证据。
4. **基准也需要迭代。** 保留一组题用于比较历代模型，持续增加新题并维护运行环境和评分脚本。

---

## 七、回到换货案例检验数据修正是否有效

按现行手册，**第 10 天可以申请换货**。先查看模型实际收到的文本，再固定同一个模型和问题，只把手册期限分别设为 14 天和 7 天。预期答案依次是「可以申请」和「已经超期」，两次都要引用输入中正确的期限。

发现系统发错了手册，就查文档版本和检索索引。若模型读到了正确条款却仍答错，可检查训练数据里的版本混淆与示范样本，再设计对照验证。修正后用独立题集复测，分开检查新版条款、第 14 天和第 15 天等边界情况，以及仍适用旧规则的场景。逐题对照时可以参考专题的[评分方法](./09_model_evaluation_metrics_and_scoring.md)和[基线比较](./10_baseline_comparison_and_regression.md)。

---

## 参考文献

1. Deng, J. et al. *ImageNet: A Large-Scale Hierarchical Image Database.* CVPR, 2009. [原文](https://doi.org/10.1109/CVPR.2009.5206848)
2. Russakovsky, O. et al. *ImageNet Large Scale Visual Recognition Challenge.* IJCV, 2015. [原文](https://arxiv.org/abs/1409.0575)
3. Rajpurkar, P. et al. *SQuAD: 100,000+ Questions for Machine Comprehension of Text.* EMNLP, 2016. [原文](https://arxiv.org/abs/1606.05250)
4. Devlin, J. et al. *BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding.* NAACL, 2019. [原文](https://arxiv.org/abs/1810.04805)
5. Radford, A. et al. *Language Models are Unsupervised Multitask Learners (GPT-2 / WebText).* OpenAI Technical Report, 2019. [原文](https://cdn.openai.com/better-language-models/language_models_are_unsupervised_multitask_learners.pdf)
6. Raffel, C. et al. *Exploring the Limits of Transfer Learning with a Unified Text-to-Text Transformer (T5 / C4).* JMLR, 2020. [原文](https://arxiv.org/abs/1910.10683)
7. Dodge, J. et al. *Documenting Large Webtext Corpora: A Case Study on the Colossal Clean Crawled Corpus.* EMNLP, 2021. [原文](https://aclanthology.org/2021.emnlp-main.98/)
8. Brown, T. et al. *Language Models are Few-Shot Learners (GPT-3).* NeurIPS, 2020. [原文](https://arxiv.org/abs/2005.14165)
9. Gao, L. et al. *The Pile: An 800GB Dataset of Diverse Text for Language Modeling.* arXiv, 2020. [原文](https://arxiv.org/abs/2101.00027)
10. Penedo, G. et al. *The RefinedWeb Dataset for Falcon LLM: Outperforming Curated Corpora with Web Data Only.* NeurIPS, 2023. [原文](https://arxiv.org/abs/2306.01116)
11. Penedo, G. et al. *The FineWeb Datasets: Decanting the Web for the Finest Text Data at Scale.* NeurIPS, 2024. [原文](https://arxiv.org/abs/2406.17557)
12. Penedo, G. et al. *FineWeb2: One Pipeline to Scale Them All — Adapting Pre-Training Data Processing to Every Language.* arXiv, 2025. [原文](https://arxiv.org/abs/2506.20920)
13. Lee, K. et al. *Deduplicating Training Data Makes Language Models Better.* ACL, 2022. [原文](https://arxiv.org/abs/2107.06499)
14. Kaplan, J. et al. *Scaling Laws for Neural Language Models.* arXiv, 2020. [原文](https://arxiv.org/abs/2001.08361)
15. Hoffmann, J. et al. *Training Compute-Optimal Large Language Models (Chinchilla).* NeurIPS, 2022. [原文](https://arxiv.org/abs/2203.15556)
16. Llama Team, AI @ Meta. *The Llama 3 Herd of Models.* arXiv, 2024. [原文](https://arxiv.org/abs/2407.21783)
17. Qwen Team. *Qwen2.5 Technical Report.* arXiv, 2024. [原文](https://arxiv.org/abs/2412.15115)
18. DeepSeek-AI. *DeepSeek-V3 Technical Report.* arXiv, 2024. [原文](https://arxiv.org/abs/2412.19437)
19. Li, J. et al. *DataComp-LM: In Search of the Next Generation of Training Sets for Language Models.* NeurIPS, 2024. [原文](https://arxiv.org/abs/2406.11794)
20. Xie, S. M. et al. *DoReMi: Optimizing Data Mixtures Speeds Up Language Model Pretraining.* NeurIPS, 2023. [原文](https://arxiv.org/abs/2305.10429)
21. Soldaini, L. et al. *Dolma: An Open Corpus of Three Trillion Tokens for Language Model Pretraining Research.* ACL, 2024. [原文](https://arxiv.org/abs/2402.00159)
22. Villalobos, P. et al. *Will We Run Out of Data? Limits of LLM Scaling Based on Human-Generated Data.* ICML, 2024. [原文](https://arxiv.org/abs/2211.04325)
23. Shumailov, I. et al. *The Curse of Recursion: Training on Generated Data Makes Models Forget.* Nature 2024. [原文](https://arxiv.org/abs/2305.17493)
24. Su, D. et al. *Nemotron-CC: Transforming Common Crawl into a Refined Long-Horizon Pretraining Dataset.* arXiv, 2024. [原文](https://arxiv.org/abs/2412.02595)
25. Gunasekar, S. et al. *Textbooks Are All You Need (Phi-1).* arXiv, 2023. [原文](https://arxiv.org/abs/2306.11644)
26. Team Olmo, Allen Institute for AI. *Olmo 3.* arXiv, 2025（2026 年修订）. [原文](https://arxiv.org/html/2512.13961v2)
27. Ouyang, L. et al. *Training Language Models to Follow Instructions with Human Feedback (InstructGPT).* NeurIPS, 2022. [原文](https://arxiv.org/abs/2203.02155)
28. Zhou, C. et al. *LIMA: Less Is More for Alignment.* NeurIPS, 2023. [原文](https://arxiv.org/abs/2305.11206)
29. Wang, Y. et al. *Self-Instruct: Aligning Language Models with Self-Generated Instructions.* ACL, 2023. [原文](https://arxiv.org/abs/2212.10560)
30. Cobbe, K. et al. *Training Verifiers to Solve Math Word Problems (GSM8K).* arXiv, 2021. [原文](https://arxiv.org/abs/2110.14168)
31. Wang, A. et al. *GLUE: A Multi-Task Benchmark and Analysis Platform for Natural Language Understanding.* ICLR, 2019. [原文](https://arxiv.org/abs/1804.07461)
32. Wang, A. et al. *SuperGLUE: A Stickier Benchmark for General-Purpose Language Understanding Systems.* NeurIPS, 2019. [原文](https://arxiv.org/abs/1905.00537)
33. Hendrycks, D. et al. *Measuring Massive Multitask Language Understanding (MMLU).* ICLR, 2021. [原文](https://arxiv.org/abs/2009.03300)
34. Huang, Y. et al. *C-Eval: A Multi-Level Multi-Discipline Chinese Evaluation Suite for Foundation Models.* NeurIPS, 2023. [原文](https://arxiv.org/abs/2305.08322)
35. Li, H. et al. *CMMLU: Measuring Massive Multitask Language Understanding in Chinese.* arXiv, 2023. [原文](https://arxiv.org/abs/2306.09212)
36. Srivastava, A. et al. *Beyond the Imitation Game: Quantifying and Extrapolating the Capabilities of Language Models (BIG-bench).* TMLR, 2023. [原文](https://arxiv.org/abs/2206.04615)
37. Chen, M. et al. *Evaluating Large Language Models Trained on Code (Codex / HumanEval).* arXiv, 2021. [原文](https://arxiv.org/abs/2107.03374)
38. Liang, P. et al. *Holistic Evaluation of Language Models (HELM).* TMLR, 2023. [原文](https://arxiv.org/abs/2211.09110)
39. Chiang, W.-L. et al. *Chatbot Arena: An Open Platform for Evaluating LLMs by Human Preference.* ICML, 2024. [原文](https://arxiv.org/abs/2403.04132)
40. Zheng, L. et al. *Judging LLM-as-a-Judge with MT-Bench and Chatbot Arena.* NeurIPS, 2023. [原文](https://arxiv.org/abs/2306.05685)
41. Jimenez, C. E. et al. *SWE-bench: Can Language Models Resolve Real-World GitHub Issues?* ICLR, 2024. [原文](https://arxiv.org/abs/2310.06770)
42. Merrill, M. A. et al. *Terminal-Bench: Benchmarking Agents on Hard, Realistic Tasks in Command Line Interfaces.* arXiv, 2026. [原文](https://arxiv.org/abs/2601.11868)
43. Rein, D. et al. *GPQA: A Graduate-Level Google-Proof Q&A Benchmark.* COLM, 2024. [原文](https://arxiv.org/abs/2311.12022)
44. Phan, L. et al. *Humanity's Last Exam.* arXiv, 2025. [原文](https://arxiv.org/abs/2501.14249)
45. Jain, N. et al. *LiveCodeBench: Holistic and Contamination Free Evaluation of Large Language Models for Code.* arXiv, 2024. [原文](https://arxiv.org/abs/2403.07974)
46. Kiela, D. et al. *Dynabench: Rethinking Benchmarking in NLP.* NAACL, 2021. [原文](https://arxiv.org/abs/2104.14337)
47. Buchanan, E. K., Zhou, C., Linderman, S. W. and Ré, C. *Benchmarks as Software: Terminal-Bench and the Case for Continuous Benchmarks.* arXiv, 2026. [原文](https://arxiv.org/abs/2611.08417)

**公开数据集**

- [Dolma 3 Mix（Olmo 3 7B 预训练）](https://huggingface.co/datasets/allenai/dolma3_mix-6T-1025-7B)
- [Dolma 3 Dolmino Mix（中期训练）](https://huggingface.co/datasets/allenai/dolma3_dolmino_mix-100B-1025)
- [Dolci-Think-SFT-7B（监督微调）](https://huggingface.co/datasets/allenai/Dolci-Think-SFT-7B)
- [Dolci-Think-DPO-7B（偏好训练）](https://huggingface.co/datasets/allenai/Dolci-Think-DPO-7B)
- [Dolci-Think-RL-7B（强化学习）](https://huggingface.co/datasets/allenai/Dolci-Think-RL-7B)
