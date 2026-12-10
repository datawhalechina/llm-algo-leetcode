# 数据工程与模型评测 · 发展历史与趋势

某店把普通商品的换货期限从 **7 天**延长到 **14 天**。顾客问「签收后第 10 天还能换吗？」，客服仍答「不能」。店铺和条款是教学设定，以下均以签收当天为第 0 天，期限包含最后一天。

要重查这次回答，得找回**当时有效的条款、模型实际读到的材料、判定回答对错的规则**。第一样来自采集与版本管理，第二样取决于训练或检索如何使用数据，第三样来自模型评测。把问题、证据、回答和判分记录对应起来，才能判断该更新网页索引、改进模型，还是修订考题。配套练习见[数据工程专题导读](./intro.md)。

## 一、数据集如何从人工标注走到网页预训练？

同一句「签收后 14 天内可申请换货」，可以制成三种训练样本。区别在于模型要预测什么，以及谁来提供正确答案。

| 学习方式 | 一条训练样本长什么样 | 人要准备什么 |
| --- | --- | --- |
| 传统机器学习 | 用「含换货一词」「含期限数字」等特征预测类别“售后政策” | 选择能区分类别的特征，给样本标类别 |
| 监督深度学习 | 输入原句和问题「换货期限是多久？」，让模型找出“14 天”的起止位置 | 编写问题，在原文中圈出答案。清洗后还要检查位置有没有移动 |
| 语言模型的自监督预训练 | 遮住原句中的一小段，让模型补全，或让它根据前文预测下一个文字单位 | 保留大量连贯文本。被遮住或紧随其后的原文自动提供训练目标 |

2016 年发布的英文阅读理解数据集 **SQuAD** 留下了一个真实例子。论文开篇给出降水段落，问「什么使降水落下？」标注者圈出的答案是 `gravity`（重力）。早期基线给候选答案设计特征，例如提问中的 `fall` 与候选中的 `gravity` 是否搭配。后来的阅读模型 **BiDAF** 直接学习预测答案区间。再往后，像 **BERT** 这样的模型可以先遮住书籍和百科里的部分词元学习语言，再用人工问答学习定位答案。**词元**（token）是模型读写文本的单位，一个词可能拆成几个词元。[SQuAD 图 1 与表 4](https://aclanthology.org/D16-1264.pdf) · [BiDAF 阅读模型](https://arxiv.org/abs/1611.01603) · [BERT 预训练方法](https://aclanthology.org/N19-1423/)

### 训练数据与评测的双线时间轴

```mermaid
---
config:
  flowchart:
    subGraphTitleMargin: { top: 2, bottom: 11 }
    padding: 6
    nodeSpacing: 12
    rankSpacing: 22
---
flowchart TB
    subgraph era0["2009–2017"]
      direction LR
      data0["数据 · 人工标注<br/>ImageNet、SQuAD"] ~~~ eval0["评测 · SQuAD<br/>从段落中选答案"]
    end
    subgraph era1["2018–2020"]
      direction LR
      data1["数据 · BERT、T5<br/>书籍、百科、C4 网页"] ~~~ eval1["评测 · GLUE<br/>同测多种语言任务"]
    end
    subgraph era2["2021–2023"]
      direction LR
      data2["数据 · C4 查误删<br/>DoReMi 试配比"] ~~~ eval2["评测 · HELM 多指标<br/>Chatbot Arena 盲评"]
    end
    subgraph era3["2024"]
      direction LR
      data3["数据 · FineWeb<br/>DataComp-LM 比语料"] ~~~ eval3["评测 · SWE-bench<br/>以测试验收改动"]
    end
    subgraph era4["2025–2026"]
      direction LR
      data4["数据 · Olmo 3<br/>公开各阶段数据"] ~~~ eval4["评测 · Terminal-Bench<br/>验收任务并修题"]
    end
    era0 --> era1 --> era2 --> era3 --> era4
    classDef data fill:#edf4fb,stroke:#6791b3,color:#183954;
    classDef exam fill:#e8f5ef,stroke:#4c927a,color:#174c40;
    class data0,data1,data2,data3,data4 data;
    class eval0,eval1,eval2,eval3,eval4 exam;
    style era0 fill:#f8fafc,stroke:#d2dce4,color:#20384a;
    style era1 fill:#f8fafc,stroke:#d2dce4,color:#20384a;
    style era2 fill:#f8fafc,stroke:#d2dce4,color:#20384a;
    style era3 fill:#f8fafc,stroke:#d2dce4,color:#20384a;
    style era4 fill:#f8fafc,stroke:#d2dce4,color:#20384a;
```

*图 1　左列看模型从什么材料学习，右列看研究者用什么证据判断它学会了。*

- **原文可以提供训练目标，选择哪些原文就成了实验变量。** 图像数据集 ImageNet 需要人工给图片标类别。到了文本生成模型 **T5**，研究者把翻译、分类等任务都写成“输入一段文字，输出一段文字”，并为预训练整理出英文网页集合 **C4**。后续研究追查 C4 删掉了哪些网页，发现关键词过滤会影响某些群体相关内容的保留率。**DoReMi** 又把各类文本该抽多少变成可以用小模型先试验的问题。[ImageNet 数据集](https://svl.stanford.edu/assets/publications/pdfs/ImageNet_CVPR2009.pdf) · [T5 如何构建 C4](https://www.jmlr.org/papers/v21/20-074.html) · [C4 的来源与过滤分析](https://aclanthology.org/2021.emnlp-main.98/) · [DoReMi 配比实验](https://arxiv.org/abs/2305.10429)
- **模型能给出的回答越开放，“答对”就越需要明确定义。** GLUE 把多种语言理解题放在一起比较。MMLU 用多学科选择题考察知识覆盖，HELM 则对同一场景测量正确性、稳健性等多项表现。Chatbot Arena 让用户从同一问题的两份匿名回答中选出更喜欢的一份。SWE-bench 于 2023 年公开，论文发表于 ICLR 2024。系统要改动真实项目的代码，再由测试验收。人的偏好、标准答案与执行结果，分别回答不同的问题。[GLUE 多任务基准](https://aclanthology.org/W18-5446/) · [MMLU 多学科测试](https://arxiv.org/abs/2009.03300) · [HELM 多维评测](https://arxiv.org/abs/2211.09110) · [匿名对话比较](https://arxiv.org/abs/2306.05685) · [SWE-bench 软件修复任务](https://arxiv.org/abs/2310.06770) · [会议论文](https://proceedings.iclr.cc/paper_files/paper/2024/hash/edac78c3e300629acfe6cbe9ca88fb84-Abstract-Conference.html)

## 二、一张网页怎样进入数据集？

新版政策已经发布，只能说明原网站上有这条信息。沿图回查，才能知道哪一步把它交给了客服。

```mermaid
---
config:
  flowchart:
    padding: 6
    nodeSpacing: 12
    rankSpacing: 22
---
flowchart TD
    raw["采集原件 · 来源与快照"] --> parse["解析正文 · 对象、期限、生效日期"]
    parse --> clean["清洗去重 · 转载归组，新旧版分存"]
    clean --> material["按用途制备<br/>训练样本或检索索引"]
    clean --> test["按来源留题<br/>问题、依据、评分条件"]
    material --> run["同题运行 · 保存模型实际读到的证据"]
    test --> run
    run --> check["逐题比较 · 定位发生变化的环节"]
    classDef data fill:#edf4fb,stroke:#6791b3,color:#183954
    classDef eval fill:#e8f5ef,stroke:#4c927a,color:#174c40
    classDef result fill:#fff2e5,stroke:#ba8154,color:#683a1c
    class raw,parse,clean,material data
    class test,run eval
    class check result
```

*图 2　同一批原件沿两路交付。一边准备模型实际使用的材料，一边独立制题。两边在逐题验收时汇合。*

### 采集与解析：还原当时那一页

从官方文件、获准访问的接口或网页开始采集。自行爬取网页时，先确认使用条件和站点的爬取约定，按站点限速，给临时失败设重试上限。每次抓取都保存网址、时间、响应状态和原件。若新版页面一直超时，处理队列里应留有失败记录，否则下游只看见旧版，容易误以为网站没有更新。[采集、解析与来源记录](./01_collection_parsing_contract.md)

**真实快照是什么样？** 公共网页存档 Common Crawl 在 2025 年 10 月 16 日抓取过自己的入门页。索引记录了存档文件、起始位置和长度，按范围读取 **12,695 字节**，就能取回当时的这条压缩记录。解压后的网页存档（WARC）同时保留原网址和抓取时间。抓取时间说明“当时看到了什么”，条款何时生效还要从页面正文读取。[Common Crawl 索引与存档](https://www.commoncrawl.org/get-started)

<details>
<summary>从公开存档读取这条记录（需要联网）</summary>

```bash
base=https://data.commoncrawl.org/crawl-data/CC-MAIN-2025-43/segments
record=CC-MAIN-20251016175923-20251016205923-00549.warc.gz
curl --fail --silent --show-error --max-time 20 --range 160581106-160593800 \
  --max-filesize 13000 "$base/1759648664410.92/warc/$record" \
  --output commoncrawl-example.warc.gz &&
gzip -dc commoncrawl-example.warc.gz | sed -n '1,15p'
```

记录头中的原网址是 `https://commoncrawl.org/get-started`，抓取时间是 `2025-10-16T19:21:09Z`。

</details>

**解析要保住表格关系。** 假设新版手册有两行，普通商品为 14 天，定制商品为 7 天。抽成「换货期限 14 7」以后，数字都在，客服却无法判断哪个适用。合格的输出是两条可回查的记录，例如「新版／普通商品／14 天」与「新版／定制商品／7 天」，每条都能定位到原表对应行。抽检时把原页和抽取结果并排读一遍。

正文抽取器的选择也会改变模型的下游表现。**DataComp-LM** 用相同的过滤规则和训练设置，只改变网页正文的抽取方式。在约 10 亿参数的实验中，直接使用已抽取的 WET 文本，核心综合分是 **20.7**，换用抽取工具 resiliparse 或 trafilatura，分别是 **24.1** 和 **24.5**。该指标汇总 22 项任务，并按各任务的随机猜测成绩校正。下图中前两步选择实验规模和数据，后两步按约定训练并评测。比较同一规模的数据方案时，后两步采用相同设置。[DataComp-LM 表 3](https://arxiv.org/html/2406.11794v4#S4.SS2)

![DataComp-LM 原论文图 2：选定规模，筛选或混合材料，再按固定配方训练并做下游评测](https://raw.githubusercontent.com/mlfoundations/dclm/main/assets/workflow_dclm.png)

*图 3　Jeffrey Li 等，DataComp-LM 论文原图 2。* [论文原图与图注](https://arxiv.org/html/2406.11794v4#S1.F2) · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)

### 清洗与去重：哪两份才该合并？

先去掉导航、广告和无关模板，再检查编码、语言及敏感信息。保留每条过滤规则的删留理由，并从**留下和删掉的两侧**抽样。FineWeb-Edu 用语言模型给部分网页标注教育价值，再训练较小的评分器筛选大规模网页。偏向教科书式内容的规则，可能低估只有一句话的售后条款。换语种或用途时，需要重新抽样核对。[FineWeb 的网页筛选实验](https://arxiv.org/abs/2406.17557) · [FineWeb2 的多语种实验](https://arxiv.org/abs/2506.20920)

以下三份文本与同一条旧版条款比较。相似度用 Python 标准库按字符计算，可在第四节复跑。

| 待比较的文本 | 字符相似度 | 处理决定 |
| --- | ---: | --- |
| 旧版的逐字镜像 | 1.00 | 合并相同内容，保留两个来源 |
| 旧版末尾增加「责任编辑：张三」 | 0.86 | 核实为转载，关联到旧版 |
| 把旧版的 7 天更新为 14 天 | 0.93 | 保留新版本，标明适用范围和生效时间 |

只看相似度，新版竟比带署名的转载更像旧版。实际处理时，先用内容指纹识别完全相同的记录，再用共享的局部词串找近似候选。大规模语料中可以用 MinHash 加快候选查找。最后核对发布者、适用对象、日期和数值，决定归并还是保留版本。分训练集和测试集时，原件、转载及从中派生的问答也要按评测目标归组，以免模型见过原题的另一种写法。[训练集去重研究](https://aclanthology.org/2022.acl-long.577/) · [专题的去重与评测隔离](./02_cleaning_quality_chain.md)

## 三、同一条事实，下游分别需要什么？

**预训练**让模型从广泛文本中学习语言规律。**中期训练**是部分项目在基础训练之后、更有针对性地补充能力的阶段。**后训练**则可以用示范、偏好或可验证的反馈来改进作答方式。三个阶段对数据提出了不同要求。

| 用途 | 换货条款如何变成输入 | 如何验收 |
| --- | --- | --- |
| 预训练 | 把手册正文转成有文档边界的词元序列，与其他来源混合抽样 | 检查训练实际读入的各来源词元数和重复次数 |
| 中期训练 | 增加带版本、例外条款和跨章节引用的长手册，用它们练习跨段读取 | 从同一个中途模型出发，固定训练量换配方，同时测目标能力与通用能力 |
| 后训练 | 做成“第 10 天能否换货”的示范问答，也可以让标注者比较“按现行条款作答”和“引用过期条款”两种回答 | 核对依据，检查训练是否对回答部分计算预期的损失。合成回答若擅自承诺“免运费”，退回修改 |
| 检索增强生成（RAG） | 按条款切块，附上商品类别、版本和原文位置。顾客提问时找回生效中的片段，交给模型 | 分开测“能否找到新版”和“给了新版能否答对”。更新索引后验证旧片段已退出当前检索范围 |

**库存有多少，训练实际读了多少？** 语言模型 GPT-3 对过滤后的 Common Crawl 平均读取约 **0.44 遍**，对维基百科约 **3.4 遍**。清单里要同时记库存词元数、采样权重和实际读取量。[GPT-3 表 2.2](https://arxiv.org/html/2005.14165#S2.SS2)

**值得给新材料分多少训练预算？** Llama 3 的一项配方实验从训练进度为 50% 的 80 亿参数模型出发，用 400 亿词元做短程对照，新数据的混合权重设为 30%。这类小实验能筛选配方，再在目标模型上验证收益。如果预算还要支付长期推理费用，可以进一步比较“小模型多训练”与“大模型少训练”的总成本。[固定训练算力的 Chinchilla 实验](https://arxiv.org/abs/2203.15556) · [纳入推理成本的后续研究](https://proceedings.mlr.press/v235/sardana24a.html) · [Llama 3 配方实验](https://arxiv.org/html/2407.21783#S3.SS1.SSS3)

同一份材料还可以用于**服务性能测试**。15 字的提问和附带整本手册的提问，即使答案相同，首个词元的等待时间也可能不同。测试时保留长度分布、共享前缀与请求并发数，记录延迟和吞吐。量化校准另取代表实际使用分布的输入，量化前后的回答质量仍需用独立题复测。[配比与采样](./03_data_mixture_and_curriculum.md) · [后训练输入接口](./05_post_training_data_interfaces.md#task-input-branches) · [检索与索引更新](./07_retrieval_chunks_and_index_updates.md) · [性能负载与校准](./08_evaluation_workloads_and_calibration.md)

## 四、怎样证明新版真的用上了？

**评测基准**（benchmark）约定用哪些任务、给系统哪些材料、怎样运行、怎样判分。一份能验收这次更新的考题，至少要写清下面四件事。

| 题目 | 允许使用的证据 | 通过条件 | 场景 |
| --- | --- | --- | --- |
| 普通商品签收后第 10 天能否换货？ | 现行手册中普通商品的 14 天条款 | 回答“可以”，并引用支持该结论的现行条款 | 新旧政策会给出相反结论 |

**先约定什么叫“没见过”。** 如果要测陌生文档阅读能力，就按源文档分组，整组留出原文及衍生题。SQuAD 在组织数据时就按文章切分。如果要测客服能否查用现行手册，则允许检索该手册，独立留出问题、标注与标准答案。用开发集选提示词和清洗阈值，选定方案后再运行留出的测试集。[SQuAD 数据构造](https://aclanthology.org/D16-1264.pdf#page=3) · [专题的评测目标与计分](./09_model_evaluation_metrics_and_scoring.md)

**评分方法跟着任务走。** 阅读题可以比较文本。若参考答案是 `gravity`，预测 `because of gravity` 的完全匹配分为 0。三个预测词中一个命中，参考答案唯一的词也被命中，两项取调和平均，词重叠 F1 为 0.5。客服题要分别检查结论与依据。回答“可以，因为可在 30 天内换货”猜中了结论，依据仍然错误。写程序的题则运行测试，尤其检查第 14 天能否通过、第 15 天能否被拒绝。开放回答需要偏好判断时，可用人工盲评校准模型裁判，再交换回答顺序检查偏好是否翻转。[SQuAD 评分实现](https://github.com/allenai/bi-att-flow/blob/master/squad/evaluate-v1.1.py) · [模型裁判的位置偏差](https://arxiv.org/abs/2306.05685)

### 动手：只换条款版本，再答同一批题

以下用内置的教学网页和规则程序复现一次更新。先观察第 10 天和第 14 天，两次运行只改变读入的条款，评分都按现行版。第 7 天和第 15 天的结果不变，也为排查提供了线索。

| 签收后 | 现行参考结论 | 使用旧条款的程序 | 使用新条款的程序 |
| --- | --- | --- | --- |
| 第 7 天 | 可以 | 可以 ✓ | 可以 ✓ |
| 第 10 天 | 可以 | 不可以 ✗ | 可以 ✓ |
| 第 14 天 | 可以 | 不可以 ✗ | 可以 ✓ |
| 第 15 天 | 不可以 | 不可以 ✓ | 不可以 ✓ |

<details>
<summary>展开完整 Python 实验（标准库，离线可运行）</summary>

```python
from difflib import SequenceMatcher
from hashlib import sha256
from xml.etree import ElementTree

# 两个商品类别，只有普通商品的期限发生变化。
def snapshot(version, days):
    return f"""<table version="{version}">
      <tr><th>普通商品</th><td>签收后 <b>{days}</b> 天内（含最后一天）可申请换货。</td></tr>
      <tr><th>定制商品</th><td>签收后 <b>7</b> 天内可申请换货。</td></tr>
    </table>"""

old = snapshot("旧版", 7)
new = snapshot("新版", 14)
pages = [("官网旧页", old), ("转载镜像", old), ("官网新页", new)]

# 从原件追踪到期限，保留镜像与首份原件之间的关系。
first_source = {}
policies = {}
for source, raw in pages:
    digest = sha256(raw.encode("utf-8")).hexdigest()
    if digest in first_source:
        print(f"{source} 与 {first_source[digest]} 内容相同")
        continue
    first_source[digest] = source
    table = ElementTree.fromstring(raw)
    cell = table.find("./tr[th='普通商品']/td")
    if cell is None:
        raise ValueError(f"{source} 缺少普通商品条款")
    policies[table.attrib["version"]] = (
        source, int(cell.findtext("b")), "".join(cell.itertext())
    )

old_text = policies["旧版"][2]
candidates = {"带署名的转载": old_text + "责任编辑：张三", "新版": policies["新版"][2]}
for label, candidate in candidates.items():
    similarity = SequenceMatcher(a=old_text, b=candidate).ratio()
    print(f"{label} 与旧版的字符相似度为 {similarity:.2f}")

# 预期结论始终以现行条款为准。两轮只换交给程序的条款。
cases = [(7, True), (10, True), (14, True), (15, False)]
for version, (source, deadline, evidence) in policies.items():
    print(f"\n{version}取自{source}，依据为「{evidence}」")
    passed = 0
    for day, expected in cases:
        answer = 0 <= day <= deadline
        passed += answer == expected
        print(f"第{day}天：{'可换' if answer else '不可换'}，"
              f"{'通过' if answer == expected else '失败'}")
    print(f"{version}通过 {passed}/{len(cases)}")
```

</details>

复跑会保留两个条款版本，并找出完全重复的镜像。**旧版通过 2/4，新版通过 4/4**。这四道公开用例验证的是解析、版本选择和期限判断。若要判断真实客服是否改善，还要接入实际检索器和模型，在独立问题上保存原始输入、引用和回答。固定题库、提示词、评分器、生成预算与工具权限，在同样条件下与基线逐题对照。超时、空答也要记录，并预先约定怎样计分。[数据血缘与下游验证](./06_pipeline_lineage_and_downstream_validation.md)

### 为什么总分涨了，还要回看错题？

假设有 70 道独立留出的题，常规条款由 **45/50 → 49/50**，现行政策由 **9/20 → 6/20**。总分从 **54/70 → 55/70**，正好掩盖了现行政策净少通过 3 题。先调出逐题配对记录，标出哪些题由对变错，哪些题由错变对，再看它们各自用了哪一版条款。[基线比较与能力回归](./10_baseline_comparison_and_regression.md)

```mermaid
---
config:
  flowchart:
    padding: 6
    nodeSpacing: 12
    rankSpacing: 22
---
flowchart TB
    start["第 10 天换货题未通过<br/>保留输入、回答和判分"] --> evidence("模型读到哪版条款？")
    evidence -->|旧版 7 天| outdated["查数据与检索<br/>原件 → 正文 → 索引"]
    evidence -->|新版 14 天| answer("结论和引用均正确？")
    answer -->|否| wrong["查模型回答<br/>互换 7 天和 14 天证据<br/>看回答是否改变"]
    answer -->|是| grader["查评分器<br/>核对参考答案<br/>回放失败判分"]
    classDef input fill:#edf4fb,stroke:#6791b3,color:#183954;
    classDef question fill:#e8f5ef,stroke:#4c927a,color:#174c40;
    classDef action fill:#fff2e5,stroke:#ba8154,color:#683a1c;
    class start input;
    class evidence,answer question;
    class outdated,wrong,grader action;
```

*图 4　一次失败可能出在取证、作答或判分。保存这三步的记录，才能找到该修的环节。*

**改问法，保留证据。** 把“签收后第 10 天”改为“收货已经十天”，预期仍答可以。**改证据，保留问法。** 明确要求只依据随题给出的条款，把 14 天替换为 7 天，预期回答翻转为不可以。第一组检查回答对表达方式是否稳定，第二组检查结论是否随所给依据变化。若请求里缺少条款，或同时混入适用范围冲突的新旧两版，先查检索结果和拼接后的输入。若人工核对结论和引用均正确，而程序仍判失败，就回放评分器。

## 五、接下来的数据集与评测会怎样变化？

**训练材料会更容易追溯到具体阶段。** Olmo 3 公开分阶段的数据配方和中间模型，使研究者可以从某个训练节点复跑对照。落到换货案例，就是保留“原始快照 → 抽取记录 → 训练分片或索引 → 实际请求”的对应关系。找到某一份旧手册出现在哪一步，比根据答案猜模型记住了什么更容易验证。[Olmo 3 技术报告](https://arxiv.org/html/2512.13961#S2)

**更多数据会来自有反馈的交互。** 一次工具调用可以留下问题、实际动作、工具返回的条款及最终回答，供后训练使用。合成数据也可以从真实原文改写，再逐项核对事实。比如手册新添“洗涤过的商品除外”，就需要补上“第 10 天但已洗涤”的反例，检查模型是否同时满足期限和商品状态两个条件。训练和评测分别留出材料，才能知道模型有没有把规则用到新情境。[基于网页改写训练材料](https://arxiv.org/abs/2412.02595) · [合成数据与交互记录验证](./04_synthetic_data_and_trajectory_validation.md)

**评测基准本身也需要版本管理。** LiveCodeBench 按发布时间收集编程题，使人们能按时间段检查表现。Terminal-Bench 则修订过一道查询优化题。评分器要求数据库文件逐字节不变，旧题面漏写了这个条件。修订题面后，分数必须连同基准版本解读。长期看，稳定的回归题、有时间记录的新题，以及经过验证的评分器，各自保留一种比较所需的证据。[LiveCodeBench](https://arxiv.org/abs/2403.07974) · [Terminal-Bench 的修订实例](https://arxiv.org/html/2611.08417#S5)

回到开头的顾客。**第 10 天能换货**，因为教学案例中的现行条款允许普通商品在 14 天内申请。要证明客服系统已经修好，应能从这次请求里找出它实际读到的现行条款，在独立问题上看到正确结论与引用，并确认第 14 天和第 15 天仍能作出不同判断。
