# X01 · LLM 直出决策模型打 2D 格斗（电子斗蛐蛐）

> 项目类型：开放实践　运行环境：CPU 即可演示；训练复现需单张 24GB CUDA 卡

## 项目简介（100 字）

给 LLM 一个 ~300 token 的游戏状态和 8 个固定动作，让它**不经推理链、单次前向直接输出动作概率**——不写作文，只做选择。项目内置四类大脑（随机 / 规则专家 / 零样本 SemIf / 微调 kev）互相对战，用胜率回答一个可检验的问题：**4B 模型零样本提示 vs QLoRA 微调，在"直出决策"负载上差距有多大？** 全流程（环境→大脑→评估→录像→采集→训练）在一个 Notebook 内一键复跑。

## 背景知识

开始前建议具备（链接为本仓库对应章节）：

- [Part 01 硬件、数学与系统](../../../01_Hardware_Math_and_Systems/)：显存账本概念（参数量 / 激活 / 梯度各占多少）
- [Part 02 PyTorch 基础](../../../02_PyTorch_Algorithms/)：张量、autograd、训练循环基本结构
- 后训练基本概念：SFT / LoRA / QLoRA 的区别（见 [后训练专题](../../../topic_discussion/post_training_optimization/quickstart.md)）
- 推理基本概念：prefill / decode、KV cache（见 [显存与推理优化专题](../../../topic_discussion/memory_performance_tuning/intro.md)）

零基础也能 Run All 跑通演示，但要读懂"为什么 OOM / 为什么加速"需要上述基础。

### 本项目站在谁的肩膀上（Jev / SemIf / Kev / 我们的 kev）

- **Jev**（TypeSafe AI，[官网公开评测](https://evals.typesafe.ai/)）：2026 年 9 月发布的**闭源** "System One" 决策模型。它不做聊天：给它一段状态（工单、日志、JSON……）和一组预定义问题，它直接返回结构化概率（choice / score / 是否），用 RLCD（Reinforcement Learning for Calibrated Decisions）训练让报出的概率贴近真实正确率。它定义了"决策模型"这个范式。
- **SemIf**（[github.com/TheoLeeCJ/SemIf](https://github.com/TheoLeeCJ/SemIf)，MIT 协议）：Jev 接口范式的**开源复刻**——不训练，把冻结的 Qwen3.5-4B 拿来做单次前向传播，直接读各选项 token 的 logits 归一化成概率，0 个输出 token。21 个二元判断约 1 秒，比"生成 JSON 再解析"快约 5 倍，单张 3090 / Apple Silicon / 浏览器 WebGPU 均可跑。本项目的零样本大脑（SemIf 节）就是这一思路。
- **Kev**（[github.com/jaredpalmer/kev](https://github.com/jaredpalmer/kev)，Apache-2.0）：Jared Palmer 发布的**可自训的 Jev 风格开源决策模型家族**（Kev-0.8B/4B/9B/27B，基于 Qwen3.5/3.8 基座，LoRA + pointer head），API 兼容 TypeSafe System One，自带微调工具链与校准概率输出——它证明了这个范式可以自己训练、自己部署。
- **我们的 kev**（[ModelScope: MilkveScope/kev-v1](https://modelscope.cn/models/MilkveScope/kev-v1)）：沿用 Kev 的命名与"直出概率"定位，但**不是 jaredpalmer/kev 的原始发布权重**——它是我们在其思路基础上，用自采集的 2D 格斗数据、以 QLoRA 在 Qwen3.5-4B 上自行微调 2000 步得到的场景特化版本（详见下方「jev 模型链接」节）。

## 设备要求（两句话）

**演示与推理**：纯 CPU 笔记本即可（GGUF Q4 约 3GB 内存），有 Apple Silicon（Metal）或任意 CUDA 卡更快。**训练复现（可选节）**：需单张 24GB 显存 CUDA 卡（A10/4090D 实测，QLoRA NF4 峰值 13.97GB），无卡可跳过训练节不影响整本执行。

## 环境要求（一句命令）

```bash
# GPU 机器（AutoDL / 魔搭等）
pip install pyyaml numpy pygame imageio imageio-ffmpeg "transformers>=5.6" peft accelerate bitsandbytes modelscope "torch==$(python -c "import torch;print(torch.__version__.split('+')[0])")"
CMAKE_ARGS="-DGGML_CUDA=on" pip install llama-cpp-python --no-cache-dir   # 必须带 CUDA 编译，约 10-20 min

# 纯 CPU / Mac
pip install pyyaml numpy pygame imageio imageio-ffmpeg llama-cpp-python "transformers>=5.6" peft accelerate bitsandbytes modelscope
```

> ⚠️ **三个版本/编译考虑**：
> ① **GPU 机器在命令尾部追加 `"torch==<镜像自带版本>"`**（先 `python -c "import torch; print(torch.__version__)"` 查，如 `torch==2.5.1`）——pip 会回溯"已满足"的旧 torch 去满足其他包的约束（实测 accelerate 1.16 会顶掉 2.5.1），只不写 torch 挡不住；
> ② **transformers 必须 ≥5.6**——`qwen3_5` 架构只有 5.x 认识（4.x 会报 `KeyError: qwen3_5`，实测踩坑）；5.x 要求 torch≥2.6，旧 torch 镜像上会连带升级 torch——所以 torch 必须显式钉住；
> ③ **GPU 机器上 llama-cpp-python 必须带 `GGML_CUDA=on` 编译**——默认 pip 安装是 CPU 版，SemIf 决策会慢到不可用（实测 210s/决策，CUDA 版 1-3s）。`modelscope` 用于下载模型权重（第二步要用）。

**版本说明**（下表为两个真实环境验证过的版本；更低版本未验证，请以满足"最低版本"为准）：

| 包 | 最低版本 | 已验证版本 | 说明 |
|:---|:---|:---|:---|
| pyyaml | 6.0 | 6.0.3 | 配置加载，缺失会直接报错退出 |
| numpy | 1.26 | 2.5.3 | — |
| pygame | 2.5 | 2.6.1 | **录像必需**，缺失则无任何 mp4 产出 |
| imageio + imageio-ffmpeg | 2.31 / 0.4 | 2.38.0 / 0.6.0 | **录像必需**，同上 |
| llama-cpp-python | 0.2.90 | 0.3.36（CPU）/ 0.3.38（CUDA 编译） | SemIf 大脑；**GPU 机器必须 `GGML_CUDA=on` 编译**，CPU 版慢到不可用 |
| torch | 2.4 | 2.14.1（MPS）/ 2.13（CUDA） | **GPU 镜像已自带，勿让 pip 动它**（见常见问题表） |
| transformers | **5.6** | 5.18.0 | Qwen3.5（qwen3_5）架构只有 5.x 支持；4.x 加载会报 `KeyError: qwen3_5` |
| peft | 0.13 | 0.20.0（训练）/ 0.21.2（推理） | 训练环境实测 0.20.0 |
| accelerate | 1.0 | 1.15.0 | 训练节需要 |
| bitsandbytes | 0.43 | — | 仅 CUDA 训练节需要（NF4）；Mac/CPU 跳过 |

已按仓库指南装过 **`PT-SFT-CUDA`**（`llm_pt_sft_cu128`）环境的同学**直接复用即可**，只需补装演示依赖：

```bash
pip install pygame imageio imageio-ffmpeg llama-cpp-python
```

**只想快速验证能出对战录屏**（不需要任何模型）的最小安装：

```bash
pip install pyyaml numpy pygame imageio imageio-ffmpeg
```

`vllm` 仅用于可选的第 9 节 E3 prefix cache 推理优化实验（它是推理引擎，**训练用的是 PyTorch + PEFT，与 vllm 无关**；已验证 0.31；会强制替换 torch 为 CUDA 版全家桶，约 3GB），**默认不装**，对应章节自动跳过。

> ⚠️ **务必先装依赖再 Run All**：notebook 对缺失依赖的处理是"打印跳过、继续执行"，fresh 环境直接 Run All 会跑完但**一个录像都产不出**。第 0 节自检会以醒目警告提示缺失的核心依赖。

## 快速开始（一键运行）

```bash
cp project_config.example.yaml project_config.yaml
# 编辑 project_config.yaml 填模型路径（不填的章节自动跳过，不影响 Run All）
```

JupyterLab 打开 `Jev_Guy_Jupyter_Project.ipynb` → **Run All**。零配置可完整跑通主线（随机/规则大脑、环境物理、录像导出）；填入模型路径后 SemIf / kev / 采集 / 训练章节自动解锁。

**模型权重不在仓库内**（按需下载；以下路径与 `project_config.example.yaml` 缺省值一一对应，AutoDL 上照抄后 `cp` 配置即可直接用）：

```bash
# kev 成品 adapter（81MB，ModelScope）
modelscope download --model MilkveScope/kev-v1 --local_dir /root/autodl-tmp/models/kev-v1

# kev / 训练用 bf16 基座（8.8GB，二选一）
modelscope download --model Qwen/Qwen3.5-4B --local_dir /root/autodl-tmp/models/qwen35-4b-bf16
# 或：HF_ENDPOINT=https://hf-mirror.com huggingface-cli download Qwen/Qwen3.5-4B --local-dir /root/autodl-tmp/models/qwen35-4b-bf16

# SemIf 用 GGUF（2.6GB）
HF_ENDPOINT=https://hf-mirror.com huggingface-cli download \
  SandLogicTechnologies/Qwen3.5-4B-GGUF Qwen3.5-4B_Q4_k_m.gguf --local-dir /root/autodl-tmp/models/gguf
```

## jev 模型链接（kev，100 字简介）

> **kev**（[ModelScope 模型页](https://modelscope.cn/models/MilkveScope/kev-v1)，81MB LoRA adapter）是在 Qwen3.5-4B 上以 QLoRA NF4 微调 2000 步得到的直出决策模型：输入 ~300 token 游戏状态，单次前向输出 8 动作概率。实测胜率 vs random 100%（30/30）、vs 规则大脑 dvd 96.7%（29胜1负），训练峰值显存 13.97GB，24GB 单卡约 6.6 小时可复现。

> ⚠️ **归属声明**：本项目开源的 kev **不是** TypeSafe AI 的 Jev（闭源服务，未公开权重），**不是** [SemIf](https://github.com/TheoLeeCJ/SemIf) 所使用的原始冻结权重，也**不是** [jaredpalmer/kev](https://github.com/jaredpalmer/kev) 官方发布的 Kev 系列权重——它是我们遵循同一"直出概率"接口范式，在 Qwen3.5-4B 上用自采集格斗数据自行 QLoRA 微调得到的模型。SemIf 在本项目中作为**零样本基线**（不训练的冻结模型方案）参与对比。

## 场景说明

2D 格斗场地（默认 960×540）：两只"蛐蛐"（智能体）互相追击，血条归零或超时判定胜负。模型每 12 tick（5Hz）做一次决策，从 8 个离散动作（移动、攻击、格挡等）中选一个。**决策质量直接决定胜负**，因此胜率就是可读性最强的评估指标。Notebook 全程 headless（SDL_VIDEODRIVER=dummy），无显示器环境（云服务器）可跑；录像自动导出 mp4 + 关键帧 png 供回看。

## 实验设计

| 项目 | 设定 |
|:---|:---|
| 基线与候选 | 基线：random、规则专家、SemIf（零样本提示）；候选：kev（QLoRA NF4 微调 Qwen3.5-4B，step2000） |
| 工作负载与数据 | 决策负载：~300 token 状态 → 8 动作概率，5Hz；训练数据由第 7 节规则专家自采集（36k 样本 jsonl），seed 可复现 |
| 运行环境 | 推理：llama.cpp（GGUF Q4，SemIf）或 transformers（bf16，kev，MPS/CUDA/CPU 自适应）；训练：PyTorch + PEFT，QLoRA NF4，24GB 显存。**vllm 不参与训练**，仅用于第 9 节 E3 prefix cache 推理优化实验（可选） |
| 质量/正确性门槛 | kev 评估胜率：vs random ≥ 90%、vs 规则 dvd ≥ 90%（演示默认各 3 局）；实测 30 局 100% / 96.7% |
| 资源预算 | 训练约 6.6h（24GB 卡，bs8+ckpt）；推理 GGUF Q4 约 3GB 内存 |

## 结果与判断

原始结果与账本登记在 `benchmarks/results/X01_llm_direct_decision/`（配置 `outputs.directory`），判断：**accept**。

| 指标 | 结果 |
|:---|:---|
| kev 胜率 vs random | 100%（30/30，平均 19.7s 一局） |
| kev 胜率 vs 规则 dvd | 96.7%（29 胜 1 负，11 次真击杀）；零样本基线 SemIf 为 0 胜 10 负 |
| 场地迁移（零样本） | 480×270 / 600×600 无损；1920×1080 双臂同退化至 40%（瓶颈为长距追击，非 prompt 失配） |
| 训练资源（E1 账本） | 4B QLoRA 三平台账本（4050/MPS/A10）；bs8 相对 bs4 提速 ×2.95；g8 bs8 关 checkpoint 24GB OOM |
| 9B 阶梯（E2） | bf16 / bf16+ckpt 24GB 均 OOM；NF4 可训（13.97GB） |
| 推理优化（E3/E4） | vLLM prefix cache 仅并发场景有效（>页 1.61x，单流 0.97x）；GGUF Q4≈Q5，bf16 慢 5× |

**适用边界**：kev 仅在 960×540 分布内训练，超大场地长距追击退化；演示默认 3 局仅为冒烟，正式验收需 30 局。未完成实验（温度校准三档拟合、AWQ/GPTQ 混合架构线、E3c 批量吞吐）保留状态如上，未写成实测值——**暴露的问题即后续改进入口**。

## 实用场景与官方链接

| 场景 | 工具 | 官方链接 |
|:---|:---|:---|
| 本地/边缘轻量推理（无 N 卡也能跑） | llama.cpp（GGUF） | <https://github.com/ggml-org/llama.cpp> |
| 生产级高并发推理服务（prefix cache、PagedAttention） | vLLM | <https://docs.vllm.ai> |
| 低资源微调（QLoRA / LoRA） | PEFT | <https://github.com/huggingface/peft> |
| 国内模型权重下载 | ModelScope | <https://modelscope.cn> |

## 常见问题（现象 → 处理方式）

| 现象 | 处理方式 |
|:---|:---|
| pip 下载慢或镜像 404 | 终端先 `export PIP_INDEX_URL=https://pypi.org/simple PIP_DEFAULT_TIMEOUT=120 PIP_RETRIES=8`，或换国内镜像 |
| GitHub clone 卡住 / 502 | 走加速前缀：`git clone https://ghfast.top/https://github.com/...` |
| HuggingFace 下载失败 | 换镜像：`HF_ENDPOINT=https://hf-mirror.com`，或改用 modelscope |
| SemIf 决策延迟 >100s（正常应 1-3s） | 装成了 CPU 版 llama-cpp-python。GPU 机器必须：`CMAKE_ARGS="-DGGML_CUDA=on" pip install llama-cpp-python --no-cache-dir`（先 `pip uninstall -y llama-cpp-python`）。CPU 版在共享 vCPU 上实测 210s/决策，3 局评估要跑十几小时 |
| llama-cpp-python CUDA 编译失败 | 退回 CPU 版直接 `pip install llama-cpp-python`（SemIf 节可用但极慢，建议把 `demo.eval_matches` 调成 1 仅作冒烟） |
| vllm 推理报 token 超 1024 | prompt padding 后超默认长度，把 `max_model_len` 调到 2048 |
| 训练中途 OOM / 被掐断 | notebook 训练节已带 `--save-every 500` 快照机制，从最近 ckpt 恢复即可；历史切片回绕 bug 已修复（游标采样） |
| 无显示器环境 pygame 报错 | notebook 已内置 `SDL_VIDEODRIVER=dummy`，请勿删除 |
| 后台训练 Ctrl+C 杀不掉 | 用 `pkill -f train` 终止；后台任务一律 nohup + 日志落盘 |
| Mac 首次 import torch 卡几分钟 | Gatekeeper 全量扫描大 wheel 所致，属正常现象，等即可 |
| Mac 上全部章节跑完后进程退出时报 `GGML_ASSERT([rsets->data count] == 0)` | llama.cpp Metal 后端退出清理阶段的已知 bug（上游 issue #17869），发生在结果产出之后，**无害可忽略** |
| `sh -c '$VAR'` 变量不展开 | 单引号内变量不继承，训练参数一律全内联写死，避免脚本变量传递 |
| Run All 跑完但 `replays/` 里没有任何 mp4 | fresh 环境未装 pygame/imageio，相关章节被自动跳过；`pip install pygame imageio imageio-ffmpeg` 后重跑 |
| 装完依赖后 `torch.cuda.is_available()` 变 False / 报 `torchvision requires torch==X` | 镜像自带 torch 被连带升级，CUDA 版本超过驱动版本（实测元凶：accelerate 1.16 要求新 torch）。修复：重置系统（最快），或 `pip install torch==<镜像原版本> torchvision==<对应版本>` 。**预防：安装命令尾部加 `"torch==<镜像自带版本>"` 钉死**（pip 会回溯"已满足"的旧 torch，仅去掉 torch 字样挡不住）。注意 torch 2.5 及以下的旧镜像与本项目不兼容（transformers 5.x 要求 torch≥2.6），请换 PyTorch≥2.6 的新镜像 |
| `modelscope: command not found` | 没装 modelscope CLI：`pip install modelscope`（新版安装命令已包含） |
| import torch 报 `undefined symbol: ncclCommWindowRegister`（终端正常、仅 notebook kernel 里报） | 系统目录存在旧版 NCCL，被 llama_cpp 抢先加载后 torch 被迫复用。修复三步：① `mv /usr/lib/x86_64-linux-gnu/libnccl.so.2.25.1{,.bak}`（真身挪走）；② `ln -sf <site-packages>/nvidia/nccl/lib/libnccl.so.2 /usr/lib/x86_64-linux-gnu/libnccl.so.2 && ldconfig`；③ **notebook 里 torch 必须先于 llama_cpp import**（本项目自检已按此排序） |
| 加载模型报 `KeyError: qwen3_5` / `Transformers does not recognize this architecture` | transformers 4.x 不支持 Qwen3.5 架构，升级：`pip install -U "transformers>=5.6" "torch==<镜像自带版本>"`，重启 kernel 重跑 |
| import llama_cpp 报 `GLIBCXX_3.4.30 not found` | conda 自带 libstdc++ 过旧，CUDA 版 libggml 需要 GCC12 符号。修复：`ln -sf /usr/lib/x86_64-linux-gnu/libstdc++.so.6 /root/miniconda3/lib/libstdc++.so.6` 后重启 kernel（**勿用 `conda install libstdcxx-ng`**，会连带搞乱 NCCL 加载优先级） |
| 想跑第 9 节 E3（vllm）又怕搞坏环境 | 硬性约束：vllm 0.31（唯一支持 Qwen3.5 架构的版本）→ 强制 torch 2.13（cu13）→ 驱动需 ≥CUDA 13。**驱动 12.x 的旧镜像上装必坏**，让它 `[skip]` 即可；要跑就开 CUDA 12.8/13 新镜像的实例，`pip install vllm` 后验证 `torch.cuda.is_available()` 为 True |

---

本页所有实测数据均可由 `Jev_Guy_Jupyter_Project.ipynb` 复跑验证；结果账本写入 `benchmarks/results/X01_llm_direct_decision/`。
