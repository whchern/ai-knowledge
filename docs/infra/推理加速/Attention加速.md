---
title: "Attention加速"
order: 0
updated: 2025-09-20
---

## FlashAttention

在 self-attention 中，计算速度比内存速度快得多，因此进程(操作)越来越多地受到内存(HBM)访问的瓶颈。因此，FlashAttention论文的目标是尽可能高效地使用SRAM来加快计算速度。

$Attention(Q,K,V) = Softmax(\frac{QK^T}{\sqrt{d_{k}}})V$, 

其中$Q,K \in \mathbb{R}^{n\times d_k}$，令$S=QK^T$，$P=softmax(S)$，$O=PV$，其中$S$，$P$的空间复杂度是$O(N^2)$，另外还有几个带宽约束的操作：对$S$的scale, mask 和softmax操作，对$P$的 dropout操作。以下是HBM 与 SRAM 之间的数据传输过程：

![](/assets/C8QZb4vZboWzOnxuiVLcjgCtnzg.png)

### FlashAttention的优化思路

$O(N^2)$复杂度的矩阵对HBM及其重复读写是一个主要瓶颈， Flash Attention 提出了两种方法来分布解决上述问题：tiling和recomputation。

- tiling（**在不访问整个输入的情况下计算softmax**） - 注意力计算被重新构造，将输入分割成块，并通过在输入块上进行多次传递来递增地执行softmax操作。
- recomputation（**不为反向传播存储大的中间attention矩阵**） - 存储来自前向的softmax归一化因子，以便在反向中快速重新计算芯片上的 attention，这比从HBM读取中间矩阵的标准注意力方法更快。

#### Tiling

Attention算法中除了线性操作和 elementwise 外，分块计算注意力的关键部分是softmax的分块计算，向量的softmax可以计算为：


$$\begin{aligned}m(x) &:= \max_i x_i \\f(x) &:= [e^{x_1 - m(x)} \quad \dots \quad e^{x_B - m(x)}]\\\ell(x) &:= \sum_i f(x)_i\\\text{softmax}(x) &:= \frac{f(x)}{\ell(x)}\end{aligned}$$


其中$x$可以分解为$x=[x^{(1)},x^{(2)}]$，有


$$m(x)=m([x^{(1)},x^{(2)}])=max(m(x^{(1)}),m(x^{(2)}))$$


$$\begin{aligned}f(x) &=[e^{m(x^{(1)}) - m(x)}f(x^{(1)}), e^{m(x^{(2)}) - m(x)}f(x^{(2)})] \\&= [e^{m(x^{(1)}) - m(x)}[e^{x_1^{(1)}-m(x^{(1)})},...,e^{x_B^{(1)}-m(x^{(1)})}], e^{m(x^{(2)}) - m(x)}[e^{x_1^{(2)}-m(x^{(2)})},...,e^{x_B^{(2)}-m(x^{(2)})}]]\end{aligned}$$


$$\ell(x) = \ell([x^{(1)},x^{(2)}]) = e^{m(x^{(1)}) - m(x)}\ell(x^{(1)})+e^{m(x^{(2)}) - m(x)}\ell(x^{(2)})$$


$$softmax(x) = \frac{f(x)}{\ell(x)}$$


![](/assets/TZyzb3NWkoGk6Ixd1YMcRiHdncg.png)

算法并没有增加额外计算（只是将大的操作拆成多个分块逐步计算），因此其算法复杂度仍为$O(N^2d)$  ，另外由于增加了变量$\ell$，$m$，因此空间复杂度增加$O(N)$。

#### Recomputation


## Paged Attention

\>>>[vLLM：简单、快速且廉价的 LLM 服务，基于分页注意力](https://blog.vllm.com.cn/2023/06/20/vllm.html)

与传统的注意力算法不同，分页注意力允许在非连续内存空间中存储连续的键和值。分页注意力将每个序列的 KV 缓存划分为块，每个块包含固定数量 token 的键和值。在注意力计算期间，分页注意力内核有效地识别并获取这些块。

![](/assets/K2zWbDf80oyks0xfC1Qc6hR0nub.gif)

可以将块视为页面，将 token 视为字节，将序列视为进程。序列的连续*逻辑块*通过块表映射到非连续*物理块*。物理块在生成新 token 时按需分配。

![](/assets/A2MqbOfiuo7E7OxeN2Sc7ltMn3f.gif)

内存效率的提高被证明是非常有益的：它允许系统批量处理更多序列，提高 GPU 利用率，从而显着提高吞吐量。

- 分页注意力还具有另一个关键优势：高效的内存共享。例如，在*并行采样*中，从同一提示生成多个输出序列。在这种情况下，提示的计算和内存可以在输出序列之间共享。[通透理解FlashAttention(含其2代和第3代)：全面降低显存读写、加快计算速度](https://blog.csdn.net/v_JULY_v/article/details/133619540)[LLM(17)：从 FlashAttention 到 PagedAttention, 如何进一步优化 Attention 性能](https://zhuanlan.zhihu.com/p/638468472)

  ![](/assets/W3SUbipj9oUcxfxFk7oc1g6lnNf.gif)

  # 参考
