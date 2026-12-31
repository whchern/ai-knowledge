---
title: "LoRA"
order: 0
updated: 2025-02-23
---

由于大语言模型参数量十分庞大，当将其应用到下游任务时，微调全部参数需要相当高的算力。因此**高效模型微调**是大语言模型不可缺少的技术。

## LoRA（Low-Rank Adaptation of Large Language Models）

LoRA 方法 可以在缩减训练参数量和GPU显存占用的同时，使训练后的模型具有与全量微调相当的性能。**语言模型针对特定任务微调之后，权重矩阵通常具有很低的本征秩 /内在秩（Intrinsic Rank）(预训练模型拥有极小的内在维度(instrisic dimension)，即存在一个极低维度的参数，微调它和在全参数空间中微调能起到相同的效果。在预训练后，越大的模型有越小的内在维度，这也解释了为何大模型都拥有很好的few-shot能力。)**。受instrisic dimension工作的启发，LoRA作者认为参数更新过程中也存在一个**内在秩** ，参数更新量即便投影到较小的子空间中，也不会影响学习的有效性。因此，提出**固定预训练模型参数不变，在原本权重矩阵旁路添加低秩矩阵的乘积作为可训练参数，用以模拟参数的变化量**的微调方法。

假设预训练权重为$W_0\in\mathbb{R}^{d\times k}$，可训练参数为$\Delta W=BA$，其中$B\in \mathbb{R}^{d\times r}$, $A\in \mathbb{R} ^{r\times d}$。初始化时，矩阵$A$通过高斯函数初始化，矩阵$B$为零初始化，使得训练开始之前旁路对原模型不造成影响，即参数改变量为0。对于该权重的输入$x$来说，输出为：


$$h=\boldsymbol{W}_0\boldsymbol{x}+\Delta\boldsymbol{W}x=\boldsymbol{W}_0x+\frac{\alpha}{r}\boldsymbol{BAx}$$


$r$是低秩矩阵维度，$\alpha$是控制比率。LoRA 方法的计算流程如图所示：

![](/assets/nlp/LLM/Training Strategy/PEFT/LoRA/01.png)

对于使用LoRA的模型来说，由于可以将原权重与训练后权重合并，$\boldsymbol{w}=\boldsymbol{W}_0+\boldsymbol{BA}$，因此在推理时不存在额外的开销。实验中，使用LoRA方法训练的GPT-2、GPT-3模型在相近数量的可训练参数下， 性能均优于或相当于使用微调适配器和前缀微调两种微调方法。

```Python
import torch 
import torch.nn as nn
import torch.nn.functional as F
import math

class LoRALinear(nn.Module):
    def __init__(self, in_features, out_features, merge, rank=16, lora_alpha=16, dropout=0.5):
        super(LoRALinear, self).__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.merge = merge
        self.rank = rank
        self.dropout_rate = dropout
        self.lora_alpha = lora_alpha
        
        self.linear = nn.Linear(in_features, out_features)
        if rank > 0:
            self.lora_b = nn.Parameter(torch.zeros(out_features, rank))
            self.lora_a = nn.Parameter(torch.zeros(rank, in_features))
            self.scale = self.lora_alpha / self.rank
            self.linear.weight.requires_grad = False
        
        if self.dropout_rate > 0:
            self.dropout = nn.Dropout(self.dropout_rate)
        else:
            self.dropout = nn.Identity()
        
        self.initial_weights()
    
    def initial_weights(self):
        nn.init.kaiming_uniform_(self.lora_a, a=math.sqrt(5))
        nn.init.zeros_(self.lora_b)
        
    def forward(self, x):
        if self.rank > 0 and self.merge:
            output = F.linear(x, self.linear.weight + self.lora_b @ self.lora_a * self.scale, self.linear.bias)
            output = self.dropout(output)
            return output
        else:
            return self.dropout(self.linear(x))
```

## LoRA的变体

### AdaLoRA（Adaptive Budget Allocation for Parameter Efficient Fine-Tuning）

**LoRA算法给所有的低秩矩阵指定了唯一的秩，从而忽略了不同模块、不同层的参数对于微调特定任务的重要性差异（LORA将可微调参数平均分布在每个权重矩阵上，忽略了不同权重参数的重要程度，因此LORA微调的效果可能不是最优的）**。AdaLoRA在微调过程中根据各权重矩阵对下游任务的重要性动态调整秩的大小，用以进一步减少可训练参数量的同时保持或提高性能。

为了达到降秩且最小化目标矩阵与原矩阵差异的目的，常用的方法是对原矩阵进行奇异值分解并裁去较小的奇异值。然而，对于大语言模型来说，在训练过程中迭代地计算那些高维权重矩阵的奇异值是代价高昂的。因此，**AdaLoRA由对可训练参数$\Delta W$进行奇异值分解，改为令$\Delta W=P\Gamma Q$（$P$、$\Gamma$、$Q$为可训练参数，**$\Gamma$**初始化为0，$P$，$Q$用高斯分布初始化）来近似该操作。其中$\Gamma$为对角矩阵，可用一维向量表示；$P$和$Q$应近似为酉矩阵。**需在损失函数中添加以下正则化项：


$$R(\boldsymbol{P},\boldsymbol{Q})=||\boldsymbol{P}^\tau\boldsymbol{P}-\boldsymbol{I}||_F^2+||\boldsymbol{Q}^\tau\boldsymbol{Q}-\boldsymbol{I}||_F^2$$


AdaLoRA根据每个参数的重要程度自动得为其分配可微调参数的预算。**AdaLoRA采用奇异值分解(SVD)的形式参数化增量更新。这种参数化方式在规避大量SVD运算的同时，允许我们高效裁剪不重要更新中的奇异值，降低增量过程中的资源消耗。**

相比LORA，AdaLORA这种设计方式有两个优点:

- AdaLoRA**只裁剪奇异值矩阵$\Gamma$(设置为0)**，并不裁剪奇异向量，因此训练过程中更容易恢复被误删的奇异值。
- AdaLoRA的$P$和$Q$正交矩阵，而LoRA的$A$和$B$非正交。AdaLoRA训练过程中裁剪操作不会影响其他奇异值对应的奇异向量，因此训练会更稳定泛化性能更好。

在通过梯度回传更新参数，得到权重矩阵及其奇异值分解的近似解之后，需要为每一组奇异值及其奇异向量$\{P_{k,*i},\boldsymbol{\lambda}_{k,i},\boldsymbol{Q}_{k,i*}\}$计算重要性分数$S_k,i^{(t)}$。其中下标$k$是指该奇异值或奇异向量属于第$k$个权重矩阵，上标$t$指训练轮次为第$t$轮。接下来根据所有组的**重要性分数排序**来裁剪权重矩阵以达到降秩的目的。有两种方法定义该矩阵的重要程度。一种方法直接令重要性分数等于奇异值，另一种方法是用下式计算参数敏感性：


$$I(w_{ij})=|w_{ij}\bigtriangledown_{w_{ij}}\mathcal{L}|$$


**$I(w_{ij})$越大，表示模型对该参数越敏感，这个参数也就越应该被保留**。通过下述的方案来平滑化敏感性，以及量化其不确定性。


$$\bar{I}^{(t)}(w_{ij})=\beta_1\bar{I}^{(t-1)}+(1-\beta_1)I^{(t)}(w_{ij})$$


$$\bar{U}^{(t)}(w_{ij})=\beta_2\bar{U}^{(t-1)}+(1-\beta_2)|I^{(t)}(w_{ij})-\bar{I}^{(t)}(w_{ij})|$$


$$s^{(t)}(w_{ij})=\bar{I}^{(t)}\bar{U}^{(t)}$$


通过实验对上述几种重要性定义方法进行了对比，发现平滑后的参数敏感性，效果最优。故而最终的重要性分数计算式为：


$$S_{k,i}=s(\lambda_{k,i})+\frac{1}{d_1}\sum_{j=1}^{d_1}s(P_{k,ji})+\frac1d_2\sum_{j=1}^{d_2}s(Q_{k,ij})$$


- **参数更新过程：**

$\Delta _k= P_k\Lambda _kO_k, k= 1, \ldots , n$表示不同的参数矩阵；

$\Delta_k$的第i个三元组$G_{k,i}=\{P_{k*i},\Lambda_{k,i},Q_{k*i}\}$表示奇异值和它对应的奇异向量；

$P= \{ P_{k}\} _{k= 1}^{n}, \varepsilon = \{ \Lambda _{k}\} _{k= 1}^{n}, Q= \{ Q_{k}\} _{k= 1}^{n}$表示可训练的参数集合；

 $L( P, \varepsilon , Q) = C( P, \varepsilon , Q) + r\Sigma _{k= 1}^{n}R( P_{k}, Q_{k})$ 表示训练的损失函数。

训练过程中$\Lambda_k$的更新过程如下：

1. 首先进行梯度更新得到$\hat{\Lambda}_k^{(t)}:$


$$\hat{\Lambda}_k^{(t)}=\Lambda_k^{(t)}-\eta\bigtriangledown_{\Lambda_k}\:(P^k,\varepsilon^k,Q^k)$$


1. 再根据**重要性**进行梯度裁剪得到$\hat{\Lambda}_k^{(t+1)}$，仅保留重要性满足要求的奇异值，对不重要的奇异值置0：


$$\hat{\Lambda}_k^{(t+1)}=\tau(\hat{\Lambda}_k^{(t)},S_k^{(t)})$$


其中$S_k^{(t)}$表示三元组的重要性得分集合。

```Python

```

### QLoRA

### IncreLoRA

### LoRA-FA

## 微调适配器（Adapter）

## 前缀微调（PrefixTuning）
