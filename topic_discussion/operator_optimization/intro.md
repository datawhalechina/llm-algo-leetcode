# 算子优化（Operator Optimization）

同样做一次计算，为什么换成 Triton 或 CUDA 以后有时反而更慢？先核对两种实现的输出，再分清时间花在计算、数据搬运还是任务提交上。

## Task 0 · 做一次向量加法对照

向量加法用相同输入对照 PyTorch 和 Triton 的输出，区分整块和尾块。计时环节采用相同的测量范围。

## 学习路线

已定位到中间张量写回，先看图编译和融合。内核本身占主要时间时，看布局、归约与分块。若时间主要花在传输和调用间隙，直接看 Task 5 的运行时方法。

| 任务 | 解决什么问题 | 学习入口 |
|:---|:---|:---|
| Task 0 | 怎样核对相同输入的输出，并在同一范围内计时？ | [向量加法与比较基线](https://hugging-infra.datawhale.cc/learn/operator-optimization/task-0.html) |
| Task 1 | 编译器能合并哪些工作，输入变了还能复用吗？ | [图编译、融合与准备成本](https://hugging-infra.datawhale.cc/learn/operator-optimization/task-1.html) |
| Task 2 | 布局和归约怎样改变内存访问？ | [布局、逐元素融合与归约](https://hugging-infra.datawhale.cc/learn/operator-optimization/task-2.html) |
| Task 3 | 矩阵和注意力计算怎样复用数据块、减少写回？ | [矩阵分块与注意力计算](https://hugging-infra.datawhale.cc/learn/operator-optimization/task-3.html) |
| Task 4 | 配置变了，怎样核对实际运行的代码并解释快慢？ | [编译产物、资源与配置调优](https://hugging-infra.datawhale.cc/learn/operator-optimization/task-4.html) |
| Task 5 | 传输、提交和缓冲复用怎样影响等待与显存？ | [传输、提交与显存生命周期](https://hugging-infra.datawhale.cc/learn/operator-optimization/task-5.html) |
| Task 6 | 内核局部变快以后，接回组件能省多少时间？ | [接口、组件与负载复测](https://hugging-infra.datawhale.cc/learn/operator-optimization/task-6.html) |

## 按需查阅

- 想看一个算子从定位到复测的过程，读[算子优化问题链](./walkthrough.md)。遇到错误或性能回退，查[判断手册](./casebook.md)。
- 要运行练习，先看[环境 Quickstart](./quickstart.md)，再从[实验资产表](./experiment_assets.md)找对应 Notebook。要做独立的组件对照，可以进入 [Part 05 的算子优化交付项目](../../05_Integrated_Projects_and_Decisions/05_Operator_Optimization_Delivery/index.md)。
- 想查某种计算该补哪些原理，可以打开[算子机制与验证对照图](../../docs/public/topic_discussion/operator_optimization/operator_optimization_knowledge_map.svg)。想对照几种融合方式，可以看[融合图解](../../docs/public/topic_discussion/operator_optimization/operator_fusion_theme.svg)。
