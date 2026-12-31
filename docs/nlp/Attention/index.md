---
title: "Attention"
order: 2
updated: 2026-02-26
---

### 算法原理


$Attention(Q,K,V) = Softmax(\frac{QK^T}{\sqrt{d_{k}}})V$, $Q,K \in \mathbb{R}^{n\times d_k}$


给定矩阵$Q, K \in \mathbb{R}^{n \times d_k}$，每个元素是独立同分布的随机变量，期望为 0，方差为 1。

期望计算：


$$\begin{equation}\mathbb{E}(QK^\top) = \mathbb{E}\left[\sum_{i=1}^{d_k} q_i k_i^\top\right] = \sum_{i=1}^{d_k} \mathbb{E}[q_i k_i^\top] = \sum_{i=1}^{d_k} \mathbb{E}[q_i] \cdot \mathbb{E}[k_i^\top] = 0 \times 0 = 0\end{equation}$$


方差计算：


$$\begin{align}\text{Var}(QK^\top) &= \sum_{i=1}^{d_k} \text{Var}[q_i k_i^\top] = \sum_{i=1}^{d_k} \left[\mathbb{E}\left[(q_i k_i^\top)^2\right] - (\mathbb{E}[q_i k_i^\top])^2\right] \\&= \sum_{i=1}^{d_k} \left[\mathbb{E}[q_i^2] \cdot \mathbb{E}\left[(k_i^\top)^2\right] - 0\right] = \sum_{i=1}^{d_k} 1 \times 1 = d_k\end{align}$$


除以$d_k$的原因：

1. 点积方差不稳定，和模型隐藏层的维度$d_k$有关系
2. 反传梯度不稳定，过softmax梯度消失，$d_k$较大时候，输入softmax的值较大，趋向于softmax两端，容易梯度消失。

### 统计角度理解

**非参注意力池化层**

给定数据$(x_i, y_i)$, $i=1,2,...,n$

平均池化是最简单的方案：

**Nadaraya-Watson 核回归：**


$$f(x) = \frac{1}{n} \sum_{i} y_if(x) = \sum_{i=1}^{n} \frac{K(x - x_i)}{\sum_{j=1}^{n} K(x - x_j)} y_i,$$


使用高斯核 $K(u) = \frac{1}{\sqrt{2\pi}} \exp(-\frac{u^2}{2})$

那么


$$\begin{align}f(x) = \sum_{i=1}^{n} \frac{\exp\left(-\frac{1}{2}(x - x_i)^2\right)}{\sum_{j=1}^{n} \exp\left(-\frac{1}{2}(x - x_j)^2\right)} y_i \\= \sum_{i=1}^{n} \text{softmax}\left(-\frac{1}{2}(x - x_i)^2\right) y_i\end{align}$$


在之前基础上引入可以学习的 $w$


$$f(x) = \sum_{i=1}^{n} \text{softmax}\left(-\frac{1}{2}((x - x_i)w)^2\right) y_i$$


**注意力机制可以看成是一种特殊的核回归，用QK去计算Q与目标K的相似度，对V进行加权求和。**

## Co-Attention

Cross Attention

$Q$,（$K$,$V$）来自两个不同的sequence

## Self-Attention

Self Attention

$Q$,$K$,$V$来自同一sequence

## Multi-head Attention

![](/assets/NmjmbMj9loQKhIxvKSnciSsHngf.png)

Let $d$ be the embedding dimension, $n_h$ be the number of **attention heads**, $d_h$ be the **dimension per head**, and $\boldsymbol h_t \in \mathbb R^d$ be the attention input of the t-th token at an attention layer. Standard MHA first produces $\boldsymbol q_t$, $\boldsymbol k_t$, $\boldsymbol v_t \in \mathbb R^{d_h\times n_h}$ through three matrices $W^Q$，$W^K$，$W^V$$\in \mathbb R^{d_hn_h\times d}$, respectively:


$$\begin{aligned}\boldsymbol{q}_t &= W^Q \boldsymbol{h}_t, \\\boldsymbol{k}_t &= W^K \boldsymbol{h}_t, \\\boldsymbol{v}_t &= W^V \boldsymbol{h}_t,\end{aligned}$$


$$\begin{aligned}&[\boldsymbol{q}_{t,1}; \boldsymbol{q}_{t,2}; \ldots; \boldsymbol{q}_{t,n_h}] = \boldsymbol{q}_t, \\&[\boldsymbol{k}_{t,1}; \boldsymbol{k}_{t,2}; \ldots; \boldsymbol{k}_{t,n_h}] = \boldsymbol{k}_t, \\&[\boldsymbol{v}_{t,1}; \boldsymbol{v}_{t,2}; \ldots; \boldsymbol{v}_{t,n_h}] = \boldsymbol{v}_t, \\&\boldsymbol{o}_{t,i} = \sum_{j=1}^{t} \text{Softmax}_j \left( \frac{\boldsymbol{q}_{t,i}^T \boldsymbol{k}_{j,i}}{\sqrt{d_h}} \right) \boldsymbol{v}_{j,i}, \\&\boldsymbol{u}_t = W^O [\boldsymbol{o}_{t,1}; \boldsymbol{o}_{t,2}; \ldots; \boldsymbol{o}_{t,n_h}],\end{aligned}$$


## Bi-Attention(双向注意力)

Bi-Attention结合了Co-Attention和Self-Attention，它同时计算两个输入序列之间的注意力权重矩阵和每个序列内部的注意力权重矩阵。假设有两个输入序列$X=\{x_1,x_2,...,x_m\}$和$Y= \{y_1,y_2,..., y_n\}$，注意力权重矩阵 $A$ 和 $B$ 的计算方式可以表示为:


$$A= softmax(F_x(X)\cdot(F_y(Y))^T)$$


$$B= softmax(F_y(Y)\cdot(F_x(X))^T)$$


这里的 $F_x$ 和 $F_y$ 分别是将 $X$ 和 $Y$ 分别映射到特征空间的函数。

## Causal-Attention

参考：>>[click](https://blog.csdn.net/qq_24178985/article/details/140403672?spm=1001.2101.3001.6650.1&utm_medium=distribute.pc_relevant.none-task-blog-2%7Edefault%7EBlogCommendFromBaidu%7EPaidSort-1-140403672-blog-141219990.235%5Ev43%5Epc_blog_bottom_relevance_base2&depth_1-utm_source=distribute.pc_relevant.none-task-blog-2%7Edefault%7EBlogCommendFromBaidu%7EPaidSort-1-140403672-blog-141219990.235%5Ev43%5Epc_blog_bottom_relevance_base2&utm_relevant_index=2)&lt;&lt;

![](/assets/XVmmb8wULoxBzvx3YQkcafG8n1f.png)

之前的attention机制可以看成是一个前向的因果推理图`(X->Z->Y)`。基于这个图Causal Attention中把attention拆为两部分，一个是选择器(selector)，用于从数据`X`中选择合适的知识`Z`；另一个是推理器(predictor)，通过选择的`Z`去探索推理结果`Y`。

以VQA(Visual Question Answering)为例，训练集是已知的，也就是计算的可观测的`P(Y|X)`, `Z`表示训练中已有的知识，由于`Z`可以看成是从`X`中抽样出来一部分数据，所以计算的部分也叫为`IS-Sampling`。公式如下：


$$P(Y|X)=\underbrace{\sum_zP(Z=z|X)}_{\text{IS-Sampling}}P(Y|Z=z)$$


在训练过程中抽样的数据集存在潜在的偏差(bias)，即`Z&lt;-X&lt;->Y`（X与Y互为因果）, 需要进行修正，`Z`和`Y`之间的因果影响表示为 $P(Y|do(Z))$，`X->Z`的这部分可以通过对`X`进行拆解为多个不同的$\{x\}$来表示，公式如下, $x$表示可能的输入，这里叫做`CS-Samping`。


$$P(Y|do(Z))=\underbrace{\sum_xP(X=x)}_{\text{CS-Sampling}}P(Y|X=x,Z)$$


用$P(y∣do(x))$表示无偏估计的结果，也就是针对了相关的confounder(干扰因子)因素进行了调整后的结果。公式表示如下，当且仅当没有confounder时，$P(y∣do(x))=P(y∣x)$。

$$P(y∣do(x))=\sum_zP(y∣x,z)P(z)$$


结合`IS-Sampling`与`CS-Samping`得:


$$\begin{aligned}&P(Y|do(X))\\&=\underbrace{\sum_zP(Z=z|X)}_{\text{IS-Sampling}}\underbrace{\sum_xP(X=x)}_{\text{CS-Sampling}}[P(Y|Z=z,X=x)]\end{aligned}$$


##### Causal Attention网络实现

$P(Y∣Z,X)$使用一个softmax层进行计算；为了计算$P(Y∣do(X))$要对`X`和`Z`进行采样，但是前向代价过大，所以采用了**Normalized Weighted Geometric Mean (NWGM)** 的近似方法，近似后公式如下，$f(\cdot)$、$h(\cdot)$表示把输入`X`进行embedding后成为两个query set。


$$P(Y∣do(X))\approx Softmax[g(\hat Z, \hat X)]$$


`IS-Sampling`: $\hat Z = \sum_zP(Z=z|h(X))z$

`CS-Samping`:$\hat X = \sum_xP(X=x|f(X))x$

使用attention进行表示上述计算的话，In-Sample attention (IS-ATT)的结果$\hat{Z}$ 如下, $K_I$和$V_I$来**自当前的输入样本**，如RoI(Region of Interest)的特征；$Q_I$自于$h(X)$，在top-down attention中$q_I$为上下文的embedding，在self-attention中$q_I$也是RoI的特征。


$$\begin{aligned}\text { Input: } & \boldsymbol{Q}_{I}, \boldsymbol{K}_{I}, \boldsymbol{V}_{I} \\\text { Prob: } & \boldsymbol{A}_{I}=\operatorname{Softmax}\left(\boldsymbol{Q}_{I}^{T} \boldsymbol{K}_{I}\right) \\\text { Ouput: } & \hat{\boldsymbol{Z}}=\boldsymbol{V}_{I} \boldsymbol{A}_{I}\end{aligned}$$


Cross-Sample attention (CS-ATT)的结果$\hat{X}$，如下，$K_C$和$V_C$来自**训练集中的其他样本**，$Q_C$自于$f(X)$。


$$\begin{aligned}\text { Input: } & \boldsymbol{Q}_{C}, \boldsymbol{K}_{C}, \boldsymbol{V}_{C} \\\text { Prob: } & \boldsymbol{A}_{C}=\operatorname{Softmax}\left(\boldsymbol{Q}_{C}{ }^{T} \boldsymbol{K}_{C}\right) \\\text { Ouput: } & \hat{\boldsymbol{X}}=\boldsymbol{V}_{C} \boldsymbol{A}_{C}\end{aligned}$$


![](/assets/Z5F4bqnRsoW056xGgNVcNT82nNd.png)

## KV cache

[KV Cache](https://zhuanlan.zhihu.com/p/662498827)是Transformer标配的推理加速功能，transformer官方use_cache这个参数默认是True，但是它只能用于Decoder架构的模型，这是因为Decoder有Causal Mask，在推理的时候前面已经生成的字符不需要与后面的字符产生attention，从而使得前面已经计算的K和V可以缓存起来。

![](/assets/M3CUbTbqZouZZ1xuxmRcaSYGnZf.png)

**Without KV Cache:**


$$\begin{align}Att_1(Q, K, V) &= \text{softmaxed}(Q_1 K_1^T) \overrightarrow{V_1} \\Att_2(Q, K, V) &= \text{softmaxed}(Q_2 K_1^T) \overrightarrow{V_1} + \text{softmaxed}(Q_2 K_2^T) \overrightarrow{V_2} \\Att_3(Q, K, V) &= \text{softmaxed}(Q_3 K_1^T) \overrightarrow{V_1} + \text{softmaxed}(Q_3 K_2^T) \overrightarrow{V_2} + \text{softmaxed}(Q_3 K_3^T) \overrightarrow{V_3} \\Att_4(Q, K, V) &= \text{softmaxed}(Q_4 K_1^T) \overrightarrow{V_1} + \text{softmaxed}(Q_4 K_2^T) \overrightarrow{V_2} + \text{softmaxed}(Q_4 K_3^T) \overrightarrow{V_3} + \text{softmaxed}(Q_4 K_4^T) \overrightarrow{V_4}\end{align}$$


1. Without Cache的计算方式存在大量冗余计算。
2. $Att_k$ 只与$Q_k$有关。
3. 推理第$x_k$个字符的时候只需要输入字符$x_{k−1}$即可。

**KV Cache:**

缓存key和Value

```Python
if layer_past is not None:
    past_key, past_value = layer_past
    key = torch.cat((past_key, key), dim=-2)
    value = torch.cat((past_value, value), dim=-2)

    if use_cache is True:
        present = (key, value)
    else:
        present = None

    if self.reorder_and_upcast_attn:
        attn_output, attn_weights = self._upcast_and_reordered_attn(query, key, value, attention_mask, head_mask)
    else:
        attn_output, attn_weights = self._attn(query, key, value, attention_mask, head_mask)
```

当sequence特别长的时候，KV Cache其实还是个Memory刺客。

比如batch_size=32, head=32, layer=32, dim_size=4096, seq_length=2048, float32类型，则需要占用的显存为:


$$2 \times 32 \times 4096 \times 2048 \times 32 \times 4 \div 1024 \div 1024 \div 1024 \div 1024 = 64G$$


MQA和GQA为缓解KV cache过大的主要策略。

## MQA & GQA & MLA

![](/assets/AiEXbNCCToslStxv8zGc15qwnte.png)

MQA（Multi-Query Attention）由于共享了多个头的参数，限制了模型的表达能力，MQA虽然能好地支持推理加速，但是在效果上略比MHA差一点GQA（Grouped-Query Attention）就提出了一个折中的办法，既能减少MQA效果的损失，又相比MHA需要更少的缓存。但是，不管是MQA还是GQA，对于1个token来说，总是存在heads上k、v信息被压缩的情况。

### [MLA](https://kexue.fm/archives/10091)

对于K cache（例：4个head）:

![](/assets/TnbhbLLfeoW9ooxG64zcsqtMnQc.jpg)

**每个k_head附带有不同的信息，它将用这份独有的信息和对应的q_head进行attn的计算:**


$$attn\_weights=(W_Qh_i)^T(W_Kh_j)$$


$W_Q$，$W_K$是合并了所有head对应的param weight后的表达。

- **从这4个k_head中抽取出1份共有的信息，然后在做attn计算时，每个head都用这1份共有的信息做计算，则只需存这1份共有信息作为K cache了**。num_heads = 4变成num_heads = 1。
- **把每个k_head独有的（相异的）信息转移到对应的q_head上。**


$$attn\_weights=(h_i^TW_Q^TW_K)h_j$$


![](/assets/BIv1bm16uozXHAxNsRycVlCbndd.jpg)

### MLA in Deepseek

1. **Part 1 Formula**

- $d$ denote the embedding dimension
- $n_h$ denote the number of attention heads
- $d_h$ denote the dimension per head
- $h_t\in R_d$ denote the attention input for the $t$-th token at a given attention layer.

The core of MLA is the low-rank joint compression for attention keys and values to reduce Key-Value (KV) cache during inference.


$$\begin{aligned}\mathbf{c}_t^{KV} &= \mathbf{W}^{DKV} \mathbf{h}_t, \\\left[ \mathbf{k}_{t,1}^C; \mathbf{k}_{t,2}^C; \ldots; \mathbf{k}_{t,n_h}^C \right] &= \mathbf{k}_t^C = \mathbf{W}^{UK} \mathbf{c}_t^{KV}, \\\mathbf{k}_t^R &= \text{RoPE}(\mathbf{W}^{KR} \mathbf{h}_t), \\\mathbf{k}_{t,i} &= \left[ \mathbf{k}_{t,i}^C; \mathbf{k}_t^R \right], \\\left[ \mathbf{v}_{t,1}^C; \mathbf{v}_{t,2}^C; \ldots; \mathbf{v}_{t,n_h}^C \right] &= \mathbf{v}_t^C = \mathbf{W}^{UV} \mathbf{c}_t^{KV},\end{aligned}$$


- $\mathbf{c}^{KV}_t \in \mathbb R^{d_c}$ is the compressed latent vector for keys and values
- $d_c (≪ d_hn_h)$ indicates the KV compression dimension
- $W^{DKV} \in \mathbb R^{d_c\times d}$ denotes the down-projection matrix
- $W^{UK}, W^{UV} \in \mathbb R^{d_hn_h\times d_c}$ are the up-projection matrices for keys and values, respectively
- $W^{KR} \in \mathbb R^{R_d^h\times d}$ is the matrix used to produce the decoupled key that carries Rotary Positional Embedding (RoPE)
- $\text{RoPE}(\cdot)$ denotes the operation that applies RoPE matrices
- [·; ·] denotes concatenation.
- **only $c_t^{KV}$ and $k_t^R$ need to be cached during generation**


$$\begin{aligned}\mathbf{c}_t^Q &= W^{DQ} \mathbf{h}_t, \\[\mathbf{q}_{t,1}^C; \mathbf{q}_{t,2}^C; \ldots; \mathbf{q}_{t,n_h}^C] &= \mathbf{q}_t^C = W^{UQ} \mathbf{c}_t^Q, \\[\mathbf{q}_{t,1}^R; \mathbf{q}_{t,2}^R; \ldots; \mathbf{q}_{t,n_h}^R] &= \mathbf{q}_t^R = \text{RoPE}(W^{QR} \mathbf{c}_t^Q), \\\mathbf{q}_{t,i} &= [\mathbf{q}_{t,i}^C; \mathbf{q}_{t,i}^R],\end{aligned}$$


$$\begin{aligned}\mathbf{o}_{t,i} &= \sum_{j=1}^{t} \text{Softmax}_j \left( \frac{\mathbf{q}_{t,i}^T \mathbf{k}_{j,i}}{\sqrt{d_h + d_h^R}} \right) \mathbf{v}_{j,i}^C, \\\mathbf{u}_t &= W^O [\mathbf{o}_{t,1}; \mathbf{o}_{t,2}; \ldots; \mathbf{o}_{t,n_h}].\end{aligned}$$


- $c^Q_t \in \mathbb R^{d'_c}$ is the compressed latent vector for queries
- $d'_c (≪ d_hn_h)$ denotes the query  compression dimension
- $W^{DQ} \in \mathbb R^{d'_c\times d}$ , $W^{UQ}\in \mathbb R^{d_hn_h\times d'_c}$ are the down-projection and up-projection matrices for queries
- $W^{QR} \in \mathbb R^{d^R_hn_h ×d'_c}$ is the matrix to produce the decoupled queries that carry RoPE

1. **Part 2: Describe**


$$\begin{aligned}\mathbf{q}_i^{(s)} &= \mathbf{x}_i \mathbf{W}_q^{(s)} \mathcal{R}_i, \\\mathbf{k}_i^{(s)} &= \mathbf{c}_i \mathbf{W}_k^{(s)} \mathcal{R}_i, \\\mathbf{q}_t^{(s)} \mathbf{k}_i^{(s)^\top} &= \left( \mathbf{x}_t \mathbf{W}_q^{(s)} \mathcal{R}_t \right) \left( \mathbf{c}_i \mathbf{W}_k^{(s)} \mathcal{R}_i \right)^\top = \mathbf{x}_t \left( \mathbf{W}_q^{(s)} \mathcal{R}_{t-i} \mathbf{W}_k^{(s)^\top} \right) \mathbf{c}_i^\top,\end{aligned}$$

- MLA不兼容RoPE（旋转位置编码）

  - $\mathbf{W}_q^{(s)} \mathcal{R}_{t-i} \mathbf{W}_k^{(s)^\top}$无法合并为一个固定的投影矩阵了（跟位置差$t−i$相关），从而MLA的想法无法结合RoPE实现。
  - Deepseek中的MLA采取了一种混合的方法：每个Attention Head的$Q$、$K$新增$d_r$个维度用来添加RoPE，其中$K$新增的维度每个Head共享。没有RoPE的维度就可以重复MLA的操作，在推理时KV Cache只需要存$c_i$，新增的带RoPE的维度就可以用来补充位置信息，并且由于所有Head共享，所以也就只有在K Cache这里增加了$d_r$个维度：


$$\begin{aligned}\mathbf{k}_t^R &= \text{RoPE}(\mathbf{W}^{KR} \mathbf{h}_t), \\\mathbf{k}_{t,i} &= \left[ \mathbf{k}_{t,i}^C; \mathbf{k}_t^R \right].\end{aligned}$$


- Deepseek中的MLA的最终版本，还将Q的输入也改为了低秩投影形式，这与减少KV Cache无关，主要是为了减少训练期间参数量和相应的梯度所占的显存。
- LLM的推理分两部分：第一个Token的生成（Prefill）和后续每个Token的生成（Generation）。Prefill阶段涉及到对输入所有Token的并行计算，然后把对应的KV Cache存下来，这部分对于计算、带宽和显存都是瓶颈，MLA虽然增大了计算量，但KV Cache的减少也降低了显存和带宽的压力，大家半斤八两；但是Generation阶段由于每步只计算一个Token，实际上它更多的是带宽瓶颈和显存瓶颈，因此MLA的引入理论上能明显提高Generation的速度。
- 一般的LLM架构参数满足$n_h \times d_h=d$，即num_heads \* head_size = hidden_size，但DeepSeek-V2不一样，它$d_h=128$，$d=5120$，但$n_h=128$，是一般设置的3倍！这是因为MLA的KV Cache大小跟$n_h$无关，增大$n_h$只会增加计算量和提升模型能力，但不会增加KV Cache，所以不会带来速度瓶颈。

![](/assets/MBa1bRjGpoTdoAxNf5ocT7aHnzc.jpg)

## Attention **SINK**

- **注意力机制存在过度关注第一个token现象：越深的层越会关注第一个token，成为Attention Sink**

![](/assets/KhM3bKUIsocTyJxnsS7cTCxbnVf.png)

论文：

[WHEN ATTENTION SINK EMERGES IN LANGUAGE MODELS: AN EMPIRICAL VIEW](https://arxiv.org/pdf/2410.10781)

[Why do LLMs attend to the first token? ](https://arxiv.org/pdf/2504.02732)

参考博客：

[【论文分享】｜Attention Sink 何时出现在语言模型中？](https://pfcc.blog/posts/attnsink-paper-sharing)

[LLM 的注意力黑洞：为什么第一个 Token 吸走了所有注意力？](https://juejin.cn/post/7492987953251844134)

【[尝试终结Attention Sink起因的讨论](https://zhuanlan.zhihu.com/p/1932066570714215838)】

## Gated Attention

论文：[Gated Attention for Large Language Models: Non-linearity, Sparsity, and Attention-Sink-Free](https://arxiv.org/pdf/2505.06708)

参考：[NeurIPS 2025 最佳论文奖！一文详解Gated Attention](https://zhuanlan.zhihu.com/p/1977398763099297612)


![](/assets/Qh06byy6jo0QqSxrUYicNpqPnMf.png)


在 Scaled Dot-Product Attention(SDPA) 输出后（即加权 Value 之后、输出映射之前）添加一个头专属、逐元素、Sigmoid、乘性门控（G1位置），是提升模型性能最有效的方式。该门控的数学形式为：

$$Y' = Y \odot \sigma(XW_\theta)$$


其中$Y$是 SDPA 的输出（即$\text{softmax}(QK^\top/\sqrt{d_k})V$），$X$是**当前 token 的经过注意力层 pre-norm 后的隐藏状态（用于生成门控分数）**，$W_\theta$是可学习参数，$\sigma$为 Sigmoid 激活函数，$\odot$表示逐元素相乘。这一设计使门控分数依赖于当前查询 token（query-dependent），从而实现动态信息过滤。


- **引入非线性：突破注意力的低秩瓶颈**在标准多头注意力中，Value投影$W_V$与输出投影$W_O$构成连续两层线性变换。对于第$k$个注意力头，第$i$个 token 查询第$[0, i]$tokens的输出可表示为：$o_i^k = \left( \sum_{j=0}^{i} S_{ij}^k \cdot X_j W_V^k \right) W_O^k = \sum_{j=0}^{i} S_{ij}^k \cdot X_j (W_V^k W_O^k)$其中$S_{ij}^k$是注意力分数，$X_j$是第$j$个 token 的输入。由于头维度$d_k \ll d_{\text{model}}$，$W_V^k W_O^k$本质上是一个低秩线性映射，严重限制了模型的表达能力。门控机制在$W_V$与$W_O$之间引入了非线性函数，等价于：在 G1 和 G2 位置添加 Layernorm 等方法同样能带来相对 baseline 的提升。

  - **G2 (Value 输出门控)**：$o_i^k = \sum_j S_{ij}^k \cdot \text{NonLinear}(X_j W_V^k) W_O^k$
  - **G1 (SDPA 输出门控)**：$o_i^k = \text{NonLinear}\left( \sum_j S_{ij}^k \cdot X_j W_V^k \right) W_O^k=\left(\sum_j S_{ij}^k \cdot X_j W_V^k\right)\sigma(X_iW_q^k)W_O^k$
- **输入相关的稀疏性：动态过滤无关上下文**SDPA 输出门控的平均门控值仅为 0.116，且分布高度集中在 0 附近，表明其具有强稀疏性。更重要的是，该门控基于当前查询 token 的隐藏状态计算，因此是查询依赖的（query-dependent）——模型能动态判断“哪些历史上下文对当前 token 无关”，并主动抑制其贡献。相比之下，Value 层门控（G2）基于历史 token 的状态计算，无法感知当前查询意图，其门控值更高（0.221），稀疏性更弱，性能也相应较差。若强制使用非稀疏门控（如将 Sigmoid 输出限制在 [0.5, 1.0] 区间），或采用输入无关的可学习常数门控，性能增益将大幅减弱，退化到仅有增强非线性带来的提升。这进一步证明：有效的门控必须是稀疏且由当前 token 驱动的。

  ![SDPA逐元素（左）、value逐元素（中）以及使用头共享门控的SDPA逐元素（右）的门控得分均值和分布。大多数门控得分小于0.5，表明门控得分是稀疏的。其中，SDPA输出的门控得分显示出最强的稀疏性。](/assets/ByFhbSXoKoiIuux0iAIcZsRDnih.png)
- **消除Attention Sink与Massive Activation**门控注意力将首 token 的注意力占比降至 4.8%，同时将最大激活值从 1053 降至 94。值得注意的是，Value 层门控虽能抑制Massive Activation，却无法消除Attention Sink，说明Massive Activation并不是Attention Sink的充分必要条件。只有通过查询相关的稀疏门控，才能同时根除这两个现象。其背后的直觉是：Attention Sink本质上是一种“被动稀释”机制——通过将大量注意力分配给首 token，来压低其他无关 token 的分数；而门控则是一种“主动过滤”机制——直接将无关上下文的贡献置零，因此无需依赖固定的 sink token。

  - 注意力下沉（Attention Sink）：在标准 LLM 中，首 token 平均占据 46.7% 的注意力分数，并对应着巨大的 logits 数值，容易导致训练不稳定；
  - 巨量激活（Massive Activation）：早期 FFN 层输出的隐藏状态数值常超过 1000，很容易在 BF16 等低精度训练中引发数值误差，影响训练稳定与低精度部署。
- **长上下文泛化：无需重训，性能跃升**得益于“无Attention Sink”的特性，门控模型在长度外推任务中表现卓越。在使用 YaRN 将上下文从 32K 扩展至 128K 的实验中，基线模型在 128K 长度下的 RULER 得分仅为 31.7，而门控模型达到 58.8，领先近 27 个点。一种可能的解释是，基线模型依赖固定的Attention Sink来调节 Softmax 分母，当上下文长度变化时，这种静态机制难以适应；而门控模型通过动态门控分数调节信息流，具备更强的泛化能力，无需重训即可稳健处理超长序列。

## Linear Attention

## Attention 经典模型

### Transformer

#### Structure

&lt;img name="1754458187841.png" mime="image/png" scale="0.350355" src="L5ZobsqXLozsFhxJWP8c6BASnkh"/>

#### Code

```Python
      
import torch
from torch import nn
import torch.nn.functional as F
import math


class TokenEmbedding(nn.Embedding):
    def __init__(self, vocab_size, d_model):
        super(TokenEmbedding, self).__init__(vocab_size, d_model, padding_idx=1)


class PositionalEmbedding(nn.Module):
    def __init__(self, d_model, maxlen, device):
        super(PositionalEmbedding, self).__init__()
        self.encoding = torch.zeros(maxlen, d_model, device=device)
        self.encoding.requires_grad_(False)

        pos = torch.arange(0, maxlen, device=device)
        pos = pos.float().unsqueeze(1)
        _2i = torch.arange(0, d_model, 2, device=device)

        self.encoding[:, 0::2] = torch.sin(pos / (10000 ** (_2i / d_model)))
        self.encoding[:, 1::2] = torch.cos(pos / (10000 ** (_2i / d_model)))

    def forward(self, x):
        seq_len = x.shape[1]
        return self.encoding[:seq_len, :]


class TransformerEmbedding(nn.Module):
    def __init__(self, vocab_size, d_model, max_len, drop_prob, device):
        super(TransformerEmbedding, self).__init__()
        self.tok_emb = TokenEmbedding(vocab_size, d_model)
        self.pos_emb = PositionalEmbedding(d_model, max_len, device)
        self.drop_out = nn.Dropout(p=drop_prob)

    def forward(self, x):
        tok_emb = self.tok_emb(x)
        pos_emb = self.pos_emb(x)
        return self.drop_out(tok_emb + pos_emb)


class LayerNorm(nn.Module):
    def __init__(self, d_model, eps=1e-10):
        super(LayerNorm, self).__init__()
        self.gamma = nn.Parameter(torch.ones(d_model))
        self.beta = nn.Parameter(torch.zeros(d_model))
        self.eps = eps

    def forward(self, x):
        mean = x.mean(-1, keepdim=True)
        var = x.var(-1, unbiased=False, keepdim=True)
        out = (x - mean) / torch.sqrt(var + self.eps)
        out = self.gamma * out + self.beta
        return out


class PositionwiseFeedForward(nn.Module):
    def __init__(self, d_model, hidden, dropout=0.1):
        super(PositionwiseFeedForward, self).__init__()
        self.fc1 = nn.Linear(d_model, hidden)
        self.fc2 = nn.Linear(hidden, d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        x = self.fc1(x)
        x = F.relu(x)
        x = self.dropout(x)
        x = self.fc2(x)
        return x

class GroupQueryAttention(nn.Module):
    def __init__(self, d_model, n_heads, n_groups):
        super(GroupQueryAttention, self).__init__()
        self.d_model = d_model
        self.n_heads = n_heads
        self.n_groups = n_groups
        
        assert d_model % n_heads == 0
        self.n_heads_groups = self.n_heads // self.n_groups
        self.head_dim = d_model // n_heads
        
        self.w_q = nn.Linear(d_model, d_model)
        self.w_k = nn.Linear(d_model, self.n_groups * self.head_dim)
        self.w_v = nn.Linear(d_model, self.n_groups * self.head_dim)
        self.w_combine = nn.Linear(d_model, d_model)
        self.softmax = nn.Softmax(dim=-1)
    
    def expand(self, data):
        batch, time = data.shape[0], data.shape[2]
        data = data[:, :, None, :, :].expand(batch, self.n_groups, self.n_heads_groups, time, self.head_dim).contiguous()
        data = data.view(batch, self.n_groups * self.n_heads_groups, time, self.head_dim)
        
    def forward(self, q, k, v, mask=None):
        q = self.w_q(q)
        k = self.w_k(k)
        v = self.w_v(v)
        
        batch = q.shape[0]
        q = q.view(batch, -1, self.n_groups * self.n_heads_groups, self.head_dim).permute(0, 2, 1, 3)
        k = k.view(batch, -1, self.n_groups, self.head_dim).permute(0, 2, 1, 3)
        v = v.view(batch, -1, self.n_groups, self.head_dim).permute(0, 2, 1, 3)
        
        k = self.expand(k)
        v = self.expand(v)
        score = q @ k.transpose(2, 3) / math.sqrt(self.head_dim)
        if mask is not None:
            score = score.masked_fill(mask == 0, -1e9)
        score = self.softmax(score) @ v
        score = score.permute(0, 2, 1, 3).contiguous().view(batch, -1, self.d_model)
        output = self.w_combine(score)
        return output
    

class MultiHeadAttention(nn.Module):
    def __init__(self, d_model, n_head):
        super(MultiHeadAttention, self).__init__()

        self.n_head = n_head
        self.d_model = d_model
        self.w_q = nn.Linear(d_model, d_model)
        self.w_k = nn.Linear(d_model, d_model)
        self.w_v = nn.Linear(d_model, d_model)
        self.w_combine = nn.Linear(d_model, d_model)
        self.softmax = nn.Softmax(dim=-1)

    def forward(self, q, k, v, mask=None):
        batch, time, dimension = q.shape
        n_d = self.d_model // self.n_head
        q, k, v = self.w_q(q), self.w_k(k), self.w_v(v)

        q = q.view(batch, time, self.n_head, n_d).permute(0, 2, 1, 3)
        k = k.view(batch, time, self.n_head, n_d).permute(0, 2, 1, 3)
        v = v.view(batch, time, self.n_head, n_d).permute(0, 2, 1, 3)

        score = q @ k.transpose(2, 3) / math.sqrt(n_d)
        if mask is not None:
            # mask = torch.tril(torch.ones(time, time, dtype=bool))
            score = score.masked_fill(mask == 0, -1e9)
        score = self.softmax(score) @ v

        score = score.permute(0, 2, 1, 3).contiguous().view(batch, time, dimension)

        output = self.w_combine(score)
        return output


class EncoderLayer(nn.Module):
    def __init__(self, d_model, ffn_hidden, n_head, drop_prob) -> None:
        super(EncoderLayer, self).__init__()
        self.attention = MultiHeadAttention(d_model, n_head)
        self.norm1 = LayerNorm(d_model)
        self.drop1 = nn.Dropout(drop_prob)

        self.ffn = PositionwiseFeedForward(d_model, ffn_hidden, drop_prob)
        self.norm2 = LayerNorm(d_model)
        self.drop2 = nn.Dropout(drop_prob)

    def forward(self, x, mask=None):
        _x = x
        x = self.attention(x, x, x, mask)

        x = self.drop1(x)
        x = self.norm1(x + _x)

        _x = x
        x = self.ffn(x)

        x = self.drop2(x)
        x = self.norm2(x + _x)
        return x


class DecoderLayer(nn.Module):
    def __init__(self, d_model, ffn_hidden, n_head, drop_prob):
        super(DecoderLayer, self).__init__()
        self.attention1 = MultiHeadAttention(d_model, n_head)
        self.norm1 = LayerNorm(d_model)
        self.dropout1 = nn.Dropout(drop_prob)

        self.cross_attention = MultiHeadAttention(d_model, n_head)
        self.norm2 = LayerNorm(d_model)
        self.dropout2 = nn.Dropout(drop_prob)

        self.ffn = PositionwiseFeedForward(d_model, ffn_hidden, drop_prob)
        self.norm3 = LayerNorm(d_model)
        self.dropout3 = nn.Dropout(drop_prob)

    def forward(self, dec, enc, t_mask, s_mask):
        _x = dec
        x = self.attention1(dec, dec, dec, t_mask)  # 下三角掩码

        x = self.dropout1(x)
        x = self.norm1(x + _x)

        if enc is not None:
            _x = x
            x = self.cross_attention(x, enc, enc, s_mask)

            x = self.dropout2(x)
            x = self.norm2(x + _x)

        _x = x
        x = self.ffn(x)

        x = self.dropout3(x)
        x = self.norm3(x + _x)
        return x


class Encoder(nn.Module):
    def __init__(
        self,
        env_voc_size,
        max_len,
        d_model,
        ffn_hidden,
        n_head,
        n_layer,
        drop_prob,
        device,
    ):
        super(Encoder, self).__init__()

        self.embedding = TransformerEmbedding(
            env_voc_size, d_model, max_len, drop_prob, device
        )

        self.layers = nn.ModuleList(
            [
                EncoderLayer(d_model, ffn_hidden, n_head, drop_prob)
                for _ in range(n_layer)
            ]
        )

    def forward(self, x, s_mask):
        x = self.embedding(x)
        for layer in self.layers:
            x = layer(x, s_mask)
        return x


class Decoder(nn.Module):
    def __init__(
        self,
        dec_voc_size,
        max_len,
        d_model,
        ffn_hidden,
        n_head,
        n_layer,
        drop_prob,
        device,
    ):
        super(Decoder, self).__init__()

        self.embedding = TransformerEmbedding(
            dec_voc_size, d_model, max_len, drop_prob, device
        )

        self.layers = nn.ModuleList(
            [
                DecoderLayer(d_model, ffn_hidden, n_head, drop_prob)
                for _ in range(n_layer)
            ]
        )

        self.fc = nn.Linear(d_model, dec_voc_size)

    def forward(self, dec, enc, t_mask, s_mask):
        dec = self.embedding(dec)
        for layer in self.layers:
            dec = layer(dec, enc, t_mask, s_mask)

        dec = self.fc(dec)

        return dec


class Transformer(nn.Module):
    def __init__(
        self,
        src_pad_idx,
        trg_pad_idx,
        enc_voc_size,
        dec_voc_size,
        max_len,
        d_model,
        n_heads,
        ffn_hidden,
        n_layers,
        drop_prob,
        device,
    ):
        super(Transformer, self).__init__()
        self.encoder = Encoder(
            enc_voc_size,
            max_len,
            d_model,
            ffn_hidden,
            n_heads,
            n_layers,
            drop_prob,
            device,
        )
        self.decoder = Decoder(
            dec_voc_size,
            max_len,
            d_model,
            ffn_hidden,
            n_heads,
            n_layers,
            drop_prob,
            device,
        )

        self.src_pad_idx = src_pad_idx
        self.trg_pad_idx = trg_pad_idx
        self.device = device

    def make_pad_mask(self, q, k, pad_idx_q, pad_idx_k):
        len_q, len_k = q.size(1), k.size(1)

        # (Batch, Time, len_q, len_k)
        q = q.ne(pad_idx_q).unsqueeze(1).unsqueeze(3)
        q = q.repeat(1, 1, 1, len_k)

        k = k.ne(pad_idx_k).unsqueeze(1).unsqueeze(2)
        k = k.repeat(1, 1, len_q, 1)

        mask = q & k
        return mask

    def make_casual_mask(self, q, k):
        len_q, len_k = q.size(1), k.size(1)
        mask = (
            torch.tril(torch.ones(len_q, len_k)).type(torch.BoolTensor).to(self.device)
        )
        return mask

    def forward(self, src, trg):
        src_mask = self.make_pad_mask(src, src, self.src_pad_idx, self.src_pad_idx)
        trg_mask = self.make_pad_mask(
            trg, trg, self.trg_pad_idx, self.trg_pad_idx
        ) * self.make_casual_mask(trg, trg)
        src_trg_mask = self.make_pad_mask(trg, src, self.trg_pad_idx, self.src_pad_idx)

        enc = self.encoder(src, src_mask)
        ouput = self.decoder(trg, enc, trg_mask, src_trg_mask)
        return ouput


def initialize_weights(m):
    if hasattr(m, "weight") and m.weight.dim() > 1:
        nn.init.kaiming_uniform(m.weight.data)


if __name__ == "__main__":
    enc_voc_size = 5893
    dec_voc_size = 7853
    src_pad_idx = 1
    trg_pad_idx = 1
    trg_sos_idx = 2
    batch_size = 128
    max_len = 1024
    d_model = 512
    n_layers = 3
    n_heads = 2
    ffn_hidden = 1024
    drop_prob = 0.1
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    model = Transformer(
        src_pad_idx=src_pad_idx,
        trg_pad_idx=trg_pad_idx,
        d_model=d_model,
        enc_voc_size=enc_voc_size,
        dec_voc_size=dec_voc_size,
        max_len=max_len,
        ffn_hidden=ffn_hidden,
        n_heads=n_heads,
        n_layers=n_layers,
        drop_prob=drop_prob,
        device=device,
    ).to(device)

    model.apply(initialize_weights)
    src = torch.load("tensor_src.pt")
    src = torch.cat((src, torch.ones(src.shape[0], 2, dtype=torch.int)), dim=-1)
    trg = torch.load("tensor_trg.pt")

    result = model(src, trg)
    print(result, result.shape)

    
```


### Bert


### GPT
