# 实验环境

## 完整 GPU 环境

使用本目录的 [environment.yml](./environment.yml) 创建环境：

```bash
conda env create -f environment.yml
```

适用平台为 Linux x86_64，需已有 Conda、NVIDIA GPU 和支持 CUDA 12.8 的驱动。此文件通过 pip 安装 CUDA 12.8 版 PyTorch 2.10.0、vLLM 0.18.0、Transformers 4.57.6，以及 Jupyter 和四章代码所需的其他 Python 依赖；驱动和模型权重需另行准备。CUDA 组合可参考 [PyTorch 官方版本说明](https://pytorch.org/get-started/previous-versions/#v2100)和 [vLLM 0.18.0 安装说明](https://docs.vllm.ai/en/v0.18.0/getting_started/installation/gpu/)。

环境激活、Jupyter 内核注册和检查命令见 [README](./README.md#2-启动-jupyter-并选择环境)。

## Windows 与单张 4090

两个 GPU Notebook 建议统一在 **WSL2 + Ubuntu** 中执行。NVIDIA 驱动安装在 Windows 系统中，WSL 沿用该驱动；Conda 环境、模型下载和 Jupyter 在 Ubuntu 中运行。参考 [NVIDIA WSL 指南](https://docs.nvidia.com/cuda/wsl-user-guide/index.html)和 [vLLM 安装要求](https://docs.vllm.ai/en/v0.18.0/getting_started/installation/gpu/)。

首次安装 WSL 时，在管理员 PowerShell 中执行，按提示完成初始化：

```powershell
wsl --install -d Ubuntu
wsl --update
```

进入 Ubuntu 后，先用 `nvidia-smi` 确认可以看到 GPU，再按 README 创建环境。仓库、Conda 环境和模型建议保存在 Ubuntu 的 Linux 文件系统中。

| Notebook | 24GB 4090 的配置 | 可用显存预检 |
| --- | --- | --- |
| 第三章 Qwen + EAGLE-3 | `GPU_PROFILE="24gb"`，或默认 `"auto"` 自动识别 | 至少 21 GiB；基线与 EAGLE-3 依次运行 |
| 第四章 Gemma | 保留默认 FP32 与完整请求，无需降低模型规模 | 至少 8 GiB |

WSL2 的部分驱动无法返回 GPU 利用率。两章会保留 `N/A` 为缺失值；确认 Windows 上没有其他 GPU 计算任务后，可在相应配置单元设置 `ALLOW_UNKNOWN_GPU_UTILIZATION=True`。程序仍连续三次检查可用显存，并在原始记录中标明使用了人工确认。若显存本身也无法读取，应先修复驱动信息读取。

## CPU

使用 Python 3.10+。第一章可直接阅读。运行第二章需要 Jupyter、NumPy、pandas 和 Matplotlib。

```bash
python -m pip install jupyterlab ipykernel numpy pandas matplotlib
jupyter lab
```

## Qwen + EAGLE-3

使用 Linux、CUDA 可用的 NVIDIA GPU、vLLM 0.18.0，以及 `requests` 和 `prometheus-client`。上述环境文件已包含这些依赖，`VLLM_PYTHON` 默认使用当前 Notebook 的 Python。若复用单独的 vLLM 环境，可设置 `VLLM_PYTHON` 指向其解释器。

模型来源为 [Qwen3-8B](https://huggingface.co/Qwen/Qwen3-8B) 和 [Thoughtworks EAGLE-3](https://huggingface.co/thoughtworks/Qwen3-8B-Eagle3)。首次运行第三章时，配置单元会检查完整权重；缺少时自动下载到配置的 `models/Qwen3-8B` 和 `models/Qwen3-8B-Eagle3`，并显示进度。首次下载建议至少预留约 25 GiB 磁盘。

已有权重时，将两份模型放在同一 `models/` 目录中，分别命名为 `Qwen3-8B` 和 `Qwen3-8B-Eagle3`，Notebook 会向上查找此目录。也可在配置单元修改路径，或设置 `QWEN_TARGET` 和 `QWEN_EAGLE`。配置支持 Hugging Face 模型 ID 与本地目录。

配置单元提供 `GPU_PROFILE="auto" / "24gb" / "a40"`。默认按显存总量选择：24GB 卡使用 `24gb`，较大显存卡使用原 A40 配置。

| 参数 | `24gb` | `a40` |
| --- | --- | --- |
| 可用显存下限 | 21 GiB | 24 GiB 与显存总量的 55% 加 3 GiB 中较大者，A40 上约 28 GiB |
| 显存比例参数 | 24GB 卡为 0.85；在大卡上手动选择此档时按约 20.4 GiB 换算 | 0.55 |
| KV 缓存 | 512 MiB | 1024 MiB |
| 上下文上限 | 1024 Token | 2048 Token |
| 预填充调度 | 每次最多 256 Token，分块预填充 | 后端默认设置 |

两个档位均使用同一组 BF16 权重、batch=1、eager 模式和固定请求集，`full` 均包含 24 条正式请求。烟测和全量使用相同的显存门槛。A40 日志中，EAGLE-3 配置的模型加载量约 16.01 GiB；还需缓存、激活与框架开销，因此该数字不是整卡峰值。固定 KV 缓存时，缓存大小由其固定值控制，显存比例参数不构成进程显存的硬上限。

两组对照必须使用同一档参数，并为每次测量保存档位与启动命令。更换档位后重新测量，已有 A40 结果不能当作 4090 的实测结果。


## Gemma

已验证的版本是 PyTorch 2.10.0 CUDA 12.8 和 Transformers 4.57.6。上述环境文件已包含 PyTorch、Transformers 和 Accelerate。使用 [Gemma 3 1B](https://huggingface.co/google/gemma-3-1b-it) 和 [Gemma 3 270M](https://huggingface.co/google/gemma-3-270m-it)；初次下载需先取得模型访问权限，也可使用已有缓存或通过 `GEMMA_TARGET`、`GEMMA_DRAFT` 指定本地目录。

取得两个模型的访问权限后，在激活环境的终端执行：

```bash
hf auth login
```

第四章在加载前自动检查缓存，缺少时显示下载进度；下载后再依次加载词表、目标模型和草稿模型。权重默认保存到 Hugging Face 缓存，通常位于 `~/.cache/huggingface/hub/`，也可通过 `HF_HOME` 指定缓存位置。四份模型均来自上面的链接，环境创建命令只安装 Python 依赖。

当前 FP32 实验的预检要求至少 **8 GiB 可用显存**，并检查 GPU 空闲状态。`SPEC_GPU_INDEX` 是 `nvidia-smi` 看到的物理卡号；`GEMMA_CUDA_DEVICE` 是当前 Kernel 可见的设备编号。若 Kernel 只暴露一张卡，后者通常为 `0`。

已有 A40 测量中，PyTorch 峰值已分配显存约 4.9 GiB，整卡占用还包含 CUDA 等开销。24GB 4090 可以保留本章默认精度和完整扫描配置。WSL2 利用率缺失的处理与第三章一致，相关确认和显存采样会保存在实验环境记录中。

接受率为 0% 也是有效实验结果：有提议且接受数为 0 时保留数据。Qwen 的 EAGLE-3 计数校验仍要求实际核验轮数和提议数均大于 0、接受数字段存在且范围合法。Gemma 的 Prompt Lookup 若没有找到候选，提议数可以为 0，此时接受率记为缺失。

接受率的统计口径参考 [vLLM 0.18.0 指标实现](https://github.com/vllm-project/vllm/blob/v0.18.0/vllm/v1/spec_decode/metrics.py#L66-L88)。

第三章当前请求集包含普通续写与代码两类任务，全量共 24 条。每轮的草稿计数按这两类任务重新采集。

当前两任务请求集已在 A40 的 `a40` 档完成 24 条正式请求，每条新增 128 Token，每组重复三次；两类任务的严格输出一致性检查全部通过。
