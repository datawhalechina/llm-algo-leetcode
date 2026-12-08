# 06 · 推测解码原理与实验

## 项目目标

从一个小词表的采样例子出发，理解草稿起草、目标模型批量核验与拒绝修正，再用两组真实模型检查正确性和性能。实验分别考察 Qwen3-8B + EAGLE-3 的服务推理，以及 Gemma 双模型与 Prompt Lookup 的生成路径。

四个 Notebook 相互独立，每章先解释实验，再给出可执行代码。下载本目录即可运行，不依赖仓库工具或前一章的变量。安装与启动步骤见 [README](./README.md)，版本、模型来源和资源要求见[环境说明](./ENVIRONMENT.md)。

## 实验安排

| Notebook | 要回答的问题 | 运行资源 |
|:---|:---|:---|
| [01 · 原理与实验导读](./01_Speculative_Decoding_Theory.ipynb) | 起草、核验与拒绝修正怎样保持目标分布？ | 浏览器阅读 |
| [02 · CPU 模拟](./02_CPU_Simulation.ipynb) | 单词元频率和完整序列的联合分布是否接近目标？ | CPU + Python 科学计算环境 |
| [03 · Qwen + EAGLE-3](./03_Qwen_EAGLE3.ipynb) | 相同目标权重和后端下，不同草稿长度如何影响实际生成？ | 单张 CUDA GPU；24GB 档要求至少 21 GiB 可用显存 |
| [04 · Gemma 双模型实验](./04_Gemma_Speculative_Decoding.ipynb) | 手写算法是否正确？双模型与 Prompt Lookup 在长短负载下各有什么收益？ | 单张 CUDA GPU；默认 FP32 要求至少 8 GiB 可用显存 |

第三、四章可共用一张卡顺序运行；`off` 用于阅读，`smoke` 检查真实路径，`full` 执行正式测量。Windows 用户使用 WSL2 + Ubuntu；4090 档的适配参数和限制见[环境说明](./ENVIRONMENT.md#windows-与单张-4090)。

## 比较条件与验证

Qwen 对照固定目标权重、vLLM 0.18.0、BF16、生成参数与请求，以普通续写和代码两类任务比较基线与三种草稿长度。`full` 预热后完成 24 条正式请求，每组重复三次，检查输出词元或文本的一致性，并从服务指标核对实际草稿提议与接受计数。

Gemma 先用关闭 KV Cache 的手写实现观察贪心核验与随机修正，再用 Transformers 4.57.6 的缓存生成路径比较基线、双模型和 Prompt Lookup。`full` 包含长短两种负载、六种草稿长度与三次重复，共 78 条正式请求。

结果按各章实际实现保存逐请求计时、输出、草稿计数和显存记录。曲线与汇总表说明如何复算；模型下载、加载和预热不计入生成耗时。接受率为 0% 可以是有效结果，计数缺失、越界或输出正确性失败应单独处理。是否采用某个配置由正确性、耗时、波动与资源共同决定，不预设推测解码一定加速。

## 相关阅读

- [Part 02 · 23 推测解码](../../02_PyTorch_Algorithms/23_Speculative_Decoding.ipynb)：理解基础机制。
- [Part 02 · 68 推测解码选型实验](../../02_PyTorch_Algorithms/68_Speculative_Decoding_Benchmark.ipynb)：比较不同实现与约束。
- [环境与运行说明](./README.md)：创建环境、准备模型、选择内核和运行模式。
