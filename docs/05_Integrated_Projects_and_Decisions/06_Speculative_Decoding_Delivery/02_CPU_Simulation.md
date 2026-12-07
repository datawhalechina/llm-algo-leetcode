# 02. CPU Simulation | CPU 模拟实验

> 🚀 **云端运行环境**
>
> 本章节的实战代码可以点击以下链接在免费 GPU 算力平台上直接运行：
>
> [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/datawhalechina/llm-algo-leetcode/blob/main/05_Integrated_Projects_and_Decisions/06_Speculative_Decoding_Delivery/02_CPU_Simulation.ipynb)
> [![Open In Studio](https://img.shields.io/badge/Open%20In-ModelScope-blueviolet?logo=alibabacloud)](https://modelscope.cn/my/mynotebook) *(国内推荐：魔搭社区免费实例)*


本章不加载任何神经网络。先用固定概率分布观察单 Token 接受与修正，再用条件概率不同的四 Token 马尔可夫模型模拟一整轮多 Token 核验。最后比较完整输出序列的联合分布，避免仅检验边缘概率。

## 2.1 定义目标和草稿分布

```python
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from IPython.display import display
from itertools import product
from collections import Counter

TOKENS = np.array(list("ABCD"))#假设字典
p = np.array([.40, .20, .25, .15])#一次预测中的目标模型
q = np.array([.55, .25, .15, .05])#一次预测中的草稿模型

def acceptance_probs(p, q):
    """为词表中的每个词元计算接受概率 min(1, p/q)。p 来自目标模型，q 来自草稿模型；q 为零的词元不会被草稿抽到。"""
    return np.minimum(1., np.divide(p, q, out=np.ones_like(p), where=q>0))

def residual_distribution(p, q):
    """将各词元的正差 max(p-q, 0) 归一化。草稿被拒绝时从这个分布抽取替代词元；没有剩余概率质量时返回 None。"""
    diff = np.maximum(p-q, 0.)
    total = diff.sum()
    return diff/total if total > 0 else None

alpha = acceptance_probs(p, q)
r = residual_distribution(p, q)
display(pd.DataFrame({"token": TOKENS, "target_p": p, "draft_q": q,
                      "accept_prob": alpha, "residual_r": r}).round(4))
print("理论单位置接受率:", np.minimum(p,q).sum())
```

## 2.2 手写一次随机推测采样

`rng.choice(..., p=q)` 根据草稿分布抽样；随后比较均匀随机数和接受概率。如果失败，从完整的修正分布抽样。注意：只保存候选 Token 的概率不足以构造修正分布，需要完整的 q。

```python
def verify_sample(p, q, x, rng):
    """核验草稿提出的词元 x。返回最终输出的词元及接受标记；拒绝后用完整词表的修正分布重采样。"""
    if rng.random() < min(1., p[x]/q[x]):
        return x, True
    # 拒绝后只补目标模型比草稿模型多出的概率质量。
    r = residual_distribution(p, q)
    if r is None:
        raise RuntimeError("不应在 p=q 时拒绝候选")
    return int(rng.choice(len(p), p=r)), False

def speculative_sample(p, q, rng):
    """从 q 抽出一个草稿词元并交给目标规则核验。返回草稿、实际输出和接受标记，便于分别统计。"""
    draft = int(rng.choice(len(q), p=q))
    output, accepted = verify_sample(p, q, draft, rng)
    return draft, output, accepted

rng = np.random.default_rng(42)
records = []
for i in range(12):
    x, y, ok = speculative_sample(p, q, rng)
    records.append([i+1, TOKENS[x], TOKENS[y], ok])
display(pd.DataFrame(records, columns=["round", "draft", "output", "accepted"]))
```

## 2.3 用 100,000 次采样验证分布

为了让实验运行更快，将同一个单位置算法向量化。比较草稿频率、目标概率、修正后的输出频率。采样误差并不为零，使用 6 倍二项分布标准误差作为宽松的随机测试阈值。

```python
def simulate_single(p, q, n=100_000, seed=42):
    """按固定随机种子批量重复单词元实验。返回草稿频率、最终输出频率和草稿接受率。"""
    rng = np.random.default_rng(seed)
    draft = rng.choice(len(q), size=n, p=q)
    keep = rng.random(n) < acceptance_probs(p,q)[draft]
    output = draft.copy()
    if (~keep).any():
        output[~keep] = rng.choice(len(p), size=(~keep).sum(), p=residual_distribution(p,q))
    return np.bincount(draft, minlength=len(p))/n, np.bincount(output, minlength=len(p))/n, keep.mean()

N = 100_000
draft_freq, output_freq, observed = simulate_single(p,q,N)
expected = np.minimum(p,q).sum()
result = pd.DataFrame({"token":TOKENS,"draft_empirical":draft_freq,
                       "target":p,"speculative_empirical":output_freq,
                       "abs_error":abs(output_freq-p)})
display(result.round(5))
print(f"理论接受率 {expected:.4%} | 实际接受率 {observed:.4%}")
print(f"最大绝对概率误差 {abs(output_freq-p).max():.5f}")
assert np.all(abs(output_freq-p) <= 6*np.sqrt(p*(1-p)/N)+1/N)
assert abs(observed-expected) <= 6*np.sqrt(expected*(1-expected)/N)+1/N
assert simulate_single(p,p,1000)[2] == 1.0
print("PASS: 分布、接受率及 p=q 边界条件")
result.set_index("token")[["draft_empirical","target","speculative_empirical"]].plot.bar(rot=0)
plt.ylabel("Probability"); plt.title("Single-token sampling verification"); plt.tight_layout(); plt.show()
```

## 2.4 改变草稿质量，观察接受率

令 $q_\lambda=(1-\lambda)q+\lambda p$。当 $\lambda$ 增大时，草稿分布逐渐接近目标分布。单位置理论接受率等于 $1-\frac12\sum_x|p(x)-q(x)|$。

```python
rows=[]
for lam in np.linspace(0,1,6):
    mix=(1-lam)*q+lam*p
    _, _, rate=simulate_single(p,mix,50_000,seed=43)
    rows.append([lam,np.minimum(p,mix).sum(),rate])
quality=pd.DataFrame(rows,columns=["lambda","theoretical","observed"])
display(quality.round(4))
quality.plot(x="lambda",y=["theoretical","observed"],marker="o",ylim=(0.75,1.02))
plt.ylabel("Acceptance rate"); plt.tight_layout(); plt.show()
```

## 2.5 多 Token 核验：遇到第一个错误时停止

贪心模式先模拟固定的草稿序列。目标预测中第三个位置不匹配，后续候选全部作废。若全部接受，再取额外预测。

```python
def greedy_verify(draft, target_predictions):
    """用同一位置的目标预测逐步核验草稿。返回可提交的序列及草稿接受数；全部接受时再提交一个目标词元。"""
    assert len(target_predictions)==len(draft)+1
    for i, x in enumerate(draft):
        if x != target_predictions[i]:
            # 遇到首次不一致，只提交此前认可的前缀和目标词元。
            return draft[:i]+[target_predictions[i]], i
    return draft+[target_predictions[-1]], len(draft)

assert greedy_verify(list("ABCD"),list("ABEFG")) == (list("ABE"),2)
assert greedy_verify(list("ABCD"),list("ABCDE")) == (list("ABCDE"),4)
assert greedy_verify(list("ABCD"),list("XBCDE")) == (["X"],0)
print("PASS: 首个错误、部分接受、全部接受三个场景")
print(greedy_verify(list("ABCD"),list("ABEFG")))
```

## 2.6 模拟真正的条件分布与多 Token 随机解码

定义一个四 Token 的转移矩阵，每一行表示给定上一个 Token 时下一个 Token 的概率。这里的 `P` 和 `Q` 分别模拟目标模型与草稿模型。每轮先起草，再预计算各候选位置的目标分布，依次核验，拒绝时修正并退出本轮。模拟中的矩阵查表对应真实模型中的一次批量前向，但 CPU 实验不能测量 GPU 加速。

```python
P=np.array([[.4,.2,.25,.15],[.15,.5,.2,.15],[.2,.15,.5,.15],[.2,.2,.2,.4]])
Q=np.array([[.55,.25,.15,.05],[.25,.4,.25,.10],[.2,.2,.4,.2],[.1,.3,.2,.4]])

def cpu_spec_round(prefix, gamma, rng):
    """用条件概率表模拟一轮起草和核验。返回本轮提交的词元、接受数和提议数。"""
    proposals=[]; qs=[]; state=prefix[-1]
    for _ in range(gamma):
        # 先记住当前前缀下的 q，再抽词元，供同一位置核验。
        qs.append(Q[state]); state=int(rng.choice(4,p=Q[state])); proposals.append(state)
    # 根据已知草稿序列并行查表，额外计算最后一个位置之后的分布。
    ps=P[[prefix[-1]]+proposals]
    for i,x in enumerate(proposals):
        y, ok=verify_sample(ps[i],qs[i],x,rng)
        if not ok:
            return proposals[:i]+[y], i, gamma
    return proposals+[int(rng.choice(4,p=ps[-1]))], gamma, gamma

def cpu_generate(start, length, gamma, rng):
    """从指定初始词元生成固定数量的新词元。返回生成序列及累计草稿接受数、提议数和目标调用轮数。"""
    seq=[start]; accepted=drafted=rounds=0
    while len(seq)-1<length:
        remaining=length-(len(seq)-1)
        if remaining==1:
            seq.append(int(rng.choice(4,p=P[seq[-1]]))); rounds+=1; break
        # 给修正词元或全部接受后的额外词元预留一个位置。
        out,k,g=cpu_spec_round(seq,min(gamma,remaining-1),rng)
        seq.extend(out); accepted+=k; drafted+=g; rounds+=1
    return tuple(seq[1:]), accepted, drafted, rounds

rng=np.random.default_rng(5)
seq,a,d,rounds=cpu_generate(0,12,3,rng)
print("输出:","".join(TOKENS[list(seq)]),"接受/提议:",a,d,"目标核验/预测轮数:",rounds)
```

## 2.7 验证完整序列的联合分布

从初始 Token A 出发，生成三个 Token，共有 $4^3=64$ 种可能序列。目标联合概率为 $P(A\to i)P(i\to j)P(j\to k)$。第一轮最多起草两个 Token，可以覆盖多 Token 连续接受、部分接受和拒绝。比较普通采样和推测采样的实际频率，并计算总变差距离（Total Variation Distance）。

```python
rng=np.random.default_rng(123)
N_SEQ=20_000
triples=list(product(range(4),repeat=3))
exact=np.array([P[0,i]*P[i,j]*P[j,k] for i,j,k in triples])
ordinary=Counter(); speculative=Counter(); ac=dr=rr=0
for _ in range(N_SEQ):
    i=int(rng.choice(4,p=P[0])); j=int(rng.choice(4,p=P[i])); k=int(rng.choice(4,p=P[j]))
    ordinary[i,j,k]+=1
    seq,a,d,rds=cpu_generate(0,3,2,rng); speculative[seq]+=1; ac+=a; dr+=d; rr+=rds
base_freq=np.array([ordinary[t]/N_SEQ for t in triples])
spec_freq=np.array([speculative[t]/N_SEQ for t in triples])
# 总变差距离等于各序列概率差绝对值之和的一半。
tvd=lambda a,b: .5*abs(a-b).sum()
seq_result=pd.DataFrame({"sequence":["".join(TOKENS[list(t)]) for t in triples],
                         "target_joint":exact,"ordinary":base_freq,"speculative":spec_freq})
display(seq_result.sort_values("target_joint",ascending=False).head(12).round(4))
print(f"共检验 {len(triples)} 种序列（表格展示概率最高的 12 种）")
print(f"普通采样 TVD={tvd(base_freq,exact):.4f}; 推测采样 TVD={tvd(spec_freq,exact):.4f}")
assert np.all(abs(spec_freq-exact)<=6*np.sqrt(exact*(1-exact)/N_SEQ)+1/N_SEQ)
print(f"PASS: 联合分布统计检验；草稿接受率 {ac/dr:.2%}，平均每次目标调用提交 {3*N_SEQ/rr:.3f} Token")
```

## 2.8 学习检查

完成本章 CPU 模拟实验后，请尝试回答以下问题：

1. 在推测解码中，草稿模型和目标模型分别负责什么，为什么推测解码能够减少目标模型的前向传播次数？？

2. 随机采样时，如果草稿模型给某个 Token 的概率高于目标模型，是否应该每次都接受这个 Token？为什么？

3. 当草稿 Token 被拒绝时，为什么不能直接从目标模型的原始概率分布中重新采样？

4. 在 100,000 次采样实验中，推测解码得到的 Token 出现频率是否接近目标模型的概率分布？这说明了什么？

5. 当草稿模型的概率分布越来越接近目标模型时，接受率会发生什么变化？如果两者的概率分布完全一致，接受率是多少？

6. 假设草稿模型生成了 A、B、C、D 四个 Token，其中 A、B 被接受，C 被拒绝，那么 D 是否还能继续使用？为什么？

7. CPU 模拟实验验证了推测解码的采样正确性，这是否意味着在真实大模型推理中一定能够获得加速？为什么？
