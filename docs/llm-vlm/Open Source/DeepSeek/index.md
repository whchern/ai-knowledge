---
title: "DeepSeek"
order: 3
updated: 2025-02-05
---

## [DeepSeekMOE](https://arxiv.org/pdf/2401.06066)

### **Basic Architecture**


$$\begin{aligned}\mathbf{u}_{1:T}^{l} &= \text{Self-Att}\left(\mathbf{h}_{1:T}^{l-1}\right) + \mathbf{h}_{1:T}^{l-1}, \\\mathbf{h}_t^l &= \text{FFN}\left(\mathbf{u}_t^l\right) + \mathbf{u}_t^l,\end{aligned}$$


$$\begin{aligned}\mathbf{h}_t^l &= \sum_{i=1}^{N} \left( g_{i,t} \, \text{FFN}_i \left( \mathbf{u}_t^l \right) \right) + \mathbf{u}_t^l, \\g_{i,t} &= \begin{cases} s_{i,t}, & s_{i,t} \in \text{Topk}(\{ s_{j,t} \mid 1 \leq j \leq N \}, K), \\0, & \text{otherwise},\end{cases} \\s_{i,t} &= \text{Softmax}_i \left( \mathbf{u}_t^{l^T} \mathbf{e}_i^l \right),\end{aligned}$$

- **Mixture-of-Experts for Transformers**If the $l$-th FFN is substituted with an MoE layer, the computation for its output hidden state $h^l_t$ is expressed as:

  - $T$ denotes the sequence length
  - $u^l_{1:T} \in \mathbb R^{T\times d}$ are the hidden states of all tokens after  the $l$-th attention module
  - $h^l_t \in \mathbb R^d$ is the output hidden state of the $t$-th token after the $l$-th Transformer block.

  - $N$ denotes the total number of experts
  - $\text{FFN}_i (\cdot)$ is the $i$-th expert FFN
  - $g_{i,t}$ denotes the gate value for the $i$-th expert
  - $s_{i,t}$ denotes the token-to-expert affinity
  - $\text{Topk}(\cdot, K)$ denotes the set comprising $K$ highest affinity scores among those calculated for the $t$-th token and all $N$ experts
  - $e^l_i$ is the centroid of the $i$-th expert in the $l$-th layer.

![](/assets/llm-vlm/Open Source/DeepSeek/_index/01.png)

### **DeepSeekMoE**


$$\begin{aligned}\mathbf{h}_t^l &= \sum_{i=1}^{mN} \left( g_{i,t} \, \text{FFN}_i \left( \mathbf{u}_t^l \right) \right) + \mathbf{u}_t^l, \\g_{i,t} &= \begin{cases} s_{i,t}, & s_{i,t} \in \text{Topk}(\{ s_{j,t} \mid 1 \leq j \leq mN \}, mK), \\0, & \text{otherwise},\end{cases} \\s_{i,t} &= \text{Softmax}_i \left( \mathbf{u}_t^{l^T} \mathbf{e}_i^l \right),\end{aligned}$$

- **Fine-Grained Expert Segmentation**

  - Segment each expert $\text{FFN}$ into $m$ smaller experts by reducing the $\text{FFN}$ intermediate hidden dimension to $\frac1 m$ times its original size.

  - $mN$ denotes the total number of fine-grained experts.

$$\begin{aligned}\mathbf{h}_t^l &= \sum_{i=1}^{K_s} \text{FFN}_i \left( \mathbf{u}_t^l \right) + \sum_{i=K_s+1}^{mN} \left( g_{i,t} \, \text{FFN}_i \left( \mathbf{u}_t^l \right) \right) + \mathbf{u}_t^l, \\g_{i,t} &= \begin{cases} s_{i,t}, & s_{i,t} \in \text{Topk}(\{ s_{j,t} \mid K_s + 1 \leq j \leq mN \}, mK - K_s), \\0, & \text{otherwise},\end{cases} \\s_{i,t} &= \text{Softmax}_i \left( \mathbf{u}_t^{lT} \mathbf{e}_i^l \right).\end{aligned}$$

- **Shared Expert Isolation**自动学习的路由策略（routing strategies）在混合专家模型（Mixture of Experts, MoE）中可能遇到的一个关键问题：负载不均衡（load imbalance）。这个问题带来了两个显著的缺陷：

  - isolate $K_s$ experts to serve as shared experts.
  - The total number of routed experts is $mN − K_s$, and the number of nonzero gates is $mK − K_s$.

  1. **路由崩溃的风险（Routing Collapse）**：当模型倾向于总是选择相同的几个“专家”（即特定的子网络或模块），而忽视其他专家时，就会发生这种情况。这意味着只有少数专家被频繁使用，导致其他专家缺乏足够的训练机会。这不仅限制了模型利用其全部容量的能力，也可能降低整体模型性能，因为未充分使用的专家无法有效地贡献于任务。
  2. **计算瓶颈的加剧**：当专家分布在多个设备上时，负载不均衡可能导致某些设备过载，而其他设备则资源闲置。大部分的任务请求都被路由到同一个或同一组设备上的专家，那么这些设备将面临更大的计算压力，形成瓶颈。同时，其他设备由于接收不到足够的任务请求，造成资源浪费和效率低下。

  ## Load Balance


$$\begin{aligned}\mathcal{L}_{\text{ExpBal}} &= \alpha_1 \sum_{i=1}^{N'} f_i P_i, \\f_i &= \frac{N'}{K' T} \sum_{t=1}^{T} \mathbf{1}(\text{Token } t \text{ selects Expert } i), \\P_i &= \frac{1}{T} \sum_{t=1}^{T} s_{i,t},\end{aligned}$$

  - **Expert-Level Balance Loss.**
  
    - $\alpha _1$ is a hyper-parameter called expert-level balance factor
    - $N′$ is equal to $(mN − K_s)$ and $K′$ is equal to $(mK − K_s)$ for brevity. 
    - $\mathbf{1}(\cdot)$ denotes the indicator function.

$$\begin{aligned}\mathcal{L}_{\text{DevBal}} &= \alpha_2 \sum_{i=1}^{D} f'_i P'_i, \\f'_i &= \frac{1}{|\mathcal{E}_i|} \sum_{j \in \mathcal{E}_i} f_j, \\P'_i &= \sum_{j \in \mathcal{E}_i} P_j,\end{aligned}$$

  - **Device-Level Balance Loss.**
  
    - Partition all routed experts into $D$ groups $\{\mathcal{E}_1, \mathcal{E}_2, ..., \mathcal{E}_D\}$
  
    - $\alpha_2$ is a hyper-parameter called device-level balance factor.

## [DeepSeek LLM (5 Jan 2024)](https://arxiv.org/pdf/2401.02954)

The micro design of DeepSeek LLM largely follows the design of **LLaMA**, adopting a **Pre-Norm structure with RMSNorm** function and using **SwiGLU** as the activation function for the Feed-Forward Network (FFN), with an intermediate layer dimension of $\frac 8 3 d_{model}$. It also incorporates Rotary Embedding for positional encoding. To optimize inference cost, the 67B model uses Grouped Query Attention (GQA)  instead of the traditional Multi-Head Attention (MHA).

DeepSeek LLM 7B is a 30-layer network, while DeepSeek LLM 67B has 95 layers.

## [DeepSeek V2 (19 June 2024)](https://arxiv.org/pdf/2405.04434)

![](/assets/llm-vlm/Open Source/DeepSeek/_index/02.png)

### Basic Architecture

![MLA ensures efficient inference by significantly reducing the KV cache for generation, and DeepSeekMoE enables training strong models at an economical cost through the sparse architecture.](/assets/llm-vlm/Open Source/DeepSeek/_index/03.png)


$$\begin{aligned}\mathbf{c}_t^{KV} &= W^{DKV} \mathbf{h}_t, \\\mathbf{k}_t^C &= W^{UK} \mathbf{c}_t^{KV}, \\\mathbf{v}_t^C &= W^{UV} \mathbf{c}_t^{KV},\\\mathbf{c}_t^Q &= W^{DQ} \mathbf{h}_t,\\\mathbf{q}_t^C &= W^{UQ} \mathbf{c}_t^Q,\end{aligned}$$

- **MLA:**

  ![](/assets/llm-vlm/Open Source/DeepSeek/_index/04.png)


$$\begin{aligned}[\mathbf{q}_{t,1}^R; \mathbf{q}_{t,2}^R; \ldots; \mathbf{q}_{t,n_h}^R] &= \mathbf{q}_t^R = \text{RoPE}(W^{QR} \mathbf{c}_t^Q), \\\mathbf{k}_t^R &= \text{RoPE}(W^{KR} \mathbf{h}_t), \\\mathbf{q}_{t,i} &= [\mathbf{q}_{t,i}^C; \mathbf{q}_{t,i}^R], \\\mathbf{k}_{t,i} &= [\mathbf{k}_{t,i}^C; \mathbf{k}_t^R], \\\mathbf{o}_{t,i} &= \sum_{j=1}^{t} \text{Softmax}_j \left( \frac{\mathbf{q}_{t,i}^T \mathbf{k}_{j,i}}{\sqrt{d_h + d_h^R}} \right) \mathbf{v}_{j,i}^C, \\\mathbf{u}_t &= W^O [\mathbf{o}_{t,1}; \mathbf{o}_{t,2}; \ldots; \mathbf{o}_{t,n_h}],\end{aligned}$$

  - **Decoupled Rotary Position Embedding:**
  
    - uses additional multi-head queries $\mathbf{q}^R_{t,i} \in \mathbb R^{d^R_h}$ and a shared key $\mathbf{k}^R_{t} \in \mathbb R^{d^R_h}$ to carry RoPE. $d^R_h$ denotes the per-head dimension of the decoupled queries and key.

  ![Comparison of the KV cache per token among different attention mechanisms](/assets/llm-vlm/Open Source/DeepSeek/_index/05.png)
- **DeepSeekMoE**

  - **Device-Limited Routing**
  
    - for each token, we first select M devices that have experts with the highest affinity scores in them. Then, we perform top-K selection among experts on these $M$ devices.
    - $M⩾ 3$, the device-limited routing can achieve a good performance roughly aligned with the unrestricted top-K routing.
  - **Auxiliary Loss for Load Balance**
  
    - **Expert-Level Balance Loss.**
    - **Device-Level Balance Loss.**

$$\begin{aligned}\mathcal{L}_{\text{CommBal}} &= \alpha_3 \sum_{i=1}^{D} f_i'' P_i'', \\f_i'' &= \frac{D}{MT} \sum_{t=1}^{T} \mathbf{1}(\text{Token } t \text{ is sent to Device } i), \\P_i'' &= \sum_{j \in \mathcal{E}_i} P_j,\end{aligned}$$

    - <strong>Communication Balance Loss.</strong>the communication balance loss is employed to encour age each device to receive around 𝑀𝑇 hidden states from other devices.
    
      - Although the device-limited routing mecha nism guarantees that the sending communication of each device is bounded, if a certain device receives more tokens than other devices, the practical communication efficiency will also be  affected. 

### **Long Context Extension**

#### [YaRN](https://arxiv.org/pdf/2309.00071)

**线性内插会改变旋转向量转动的幅度，原来距离较远的q,k点积由于旋转幅度变小，他们的点积结果会增大**，进而**导致Softmax操作过于“锐化”（趋向于0，1）**，使得注意力分布集中于少数位置，削弱模型对全局上下文的关注能力。 Yarn在 NTK-by-parts 基础上，引入注意力温度因子 t 来调整注意力分布：


$$\text{softmax}\left( \frac{q_m^T k_n}{t \sqrt{|D|}} \right), \quad \sqrt{\frac{1}{t}} = 0.1 \ln(s) + 1$$


优点：

1. 超低训练成本（0.1%预训练数据）。
2. 几乎兼容目前所有主流的Transformer实现。
3. 性能优越，无论是否微调均能在128k上下文中表现出色。

DeepSeek setting：

1. $s$: 40，$\alpha$: 1，$\beta$：32
2. $\sqrt{t} = 0.0707\ln(s) + 1$

parameter refer:[Positional Encoding](/nlp/Attention/Positional Encoding)

### RL

$\mathcal{J}_{GRPO}(\theta) = \mathbb{E} \left[ q \sim P(Q), \{o_i\}_{i=1}^G \sim \pi_{\theta_{old}}(O|q) \right]$  

$$\frac{1}{G} \sum_{i=1}^{G} \left( \min \left( \frac{\pi_\theta(o_i|q)}{\pi_{\theta_{old}}(o_i|q)} A_i, \text{clip} \left( \frac{\pi_\theta(o_i|q)}{\pi_{\theta_{old}}(o_i|q)}, 1-\epsilon, 1+\epsilon \right) A_i \right) - \beta \mathbb{D}_{KL} \left( \pi_\theta \| \pi_{ref} \right) \right),$$


$$\mathbb{D}_{KL} \left( \pi_\theta \| \pi_{ref} \right) = \frac{\pi_{ref}(o_i|q)}{\pi_\theta(o_i|q)} - \log \frac{\pi_{ref}(o_i|q)}{\pi_\theta(o_i|q)} - 1,$$


where $\epsilon$ and $\beta$ are hyper-parameters; and $A_i$ is the advantage, computed using a group of rewards $\{r_1, r_2, \ldots, r_G\}$ corresponding to the outputs within each group:


$$A_i = \frac{r_i - \text{mean}(\{r_1, r_2, \cdots, r_G\})}{\text{std}(\{r_1, r_2, \cdots, r_G\})}.$$


More detail：[RL4LLM](/nlp/LLM/Training Strategy/RL4LLM)

## [DeepSeek V3 (27 Dec 2024)](https://arxiv.org/pdf/2412.19437)

### Basic Architecture

![](/assets/llm-vlm/Open Source/DeepSeek/_index/06.png)


#### Multi-head Latent Attention (MLA) 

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


$$\begin{aligned}\mathbf{c}_t^Q &= W^{DQ} \mathbf{h}_t, \\[\mathbf{q}_{t,1}^C; \mathbf{q}_{t,2}^C; \ldots; \mathbf{q}_{t,n_h}^C] &= \mathbf{q}_t^C = W^{UQ} \mathbf{c}_t^Q, \\[\mathbf{q}_{t,1}^R; \mathbf{q}_{t,2}^R; \ldots; \mathbf{q}_{t,n_h}^R] &= \mathbf{q}_t^R = \text{RoPE}(W^{QR} \mathbf{c}_t^Q), \\\mathbf{q}_{t,i} &= [\mathbf{q}_{t,i}^C; \mathbf{q}_{t,i}^R],\end{aligned}$$


$$\begin{aligned}\mathbf{o}_{t,i} &= \sum_{j=1}^{t} \text{Softmax}_j \left( \frac{\mathbf{q}_{t,i}^T \mathbf{k}_{j,i}}{\sqrt{d_h + d_h^R}} \right) \mathbf{v}_{j,i}^C, \\\mathbf{u}_t &= W^O [\mathbf{o}_{t,1}; \mathbf{o}_{t,2}; \ldots; \mathbf{o}_{t,n_h}],\end{aligned}$$


#### DeepSeekMOE

1. **Basic Architecture**

Slightly different from DeepSeek-V2, DeepSeek-V3 uses the **sigmoid function** to compute the affinity scores, and applies a **normalization** among all selected affinity scores to produce the gating values.


$$\begin{aligned}\mathbf{h}_t' &= \mathbf{u}_t + \sum_{i=1}^{N_s} \text{FFN}_i^{(s)}(\mathbf{u}_t) + \sum_{i=1}^{N_r} g_{i,t} \text{FFN}_i^{(r)}(\mathbf{u}_t), \\g_{i,t} &= \frac{g_{i,t}'}{\sum_{j=1}^{N_r} g_{j,t}'}, \\g_{i,t}' &= \begin{cases} s_{i,t}, & \text{if } s_{i,t} \in \text{Topk}(\{s_{j,t} \mid 1 \leq j \leq N_r\}, K_r), \\0, & \text{otherwise},\end{cases} \\s_{i,t} &= \text{Sigmoid}(\mathbf{u}_t^T \mathbf{e}_i).\end{aligned}$$


1. **Auxiliary-Loss-Free Load Balancing.**

在每个训练步骤结束的时候，如果某个专家过载，则按照某一特定比例减少其偏置量；如果某个专家负载不足，则相应的按照同一比例增加其偏置量。


$$g_{i,t}' = \begin{cases} s_{i,t}, & \text{if } s_{i,t} + b_i \in \text{Topk}(\{s_{j,t} + b_j \mid 1 \leq j \leq N_r\}, K_r), \\0, & \text{otherwise}.\end{cases}$$


More detail: [Natural Language Processing](/nlp) - Load Balance

### Multi-Token Prediction

参考：https://zhuanlan.zhihu.com/p/18056041194

![](/assets/llm-vlm/Open Source/DeepSeek/_index/07.png)

The $k$-th MTP module consists of **a shared embedding layer $\text{Emb}(\cdot)$, a shared output head $\text{OutHead}(\cdot)$, a Transformer block $TRM_k (\cdot)$, and a projection matrix.**


$$\mathbf{h}_i^{'k} = M_k \left[ \text{RMSNorm}(\mathbf{h}_i^{k-1}); \text{RMSNorm}(\text{Emb}(t_{i+k})) \right],$$


![](/assets/llm-vlm/Open Source/DeepSeek/_index/08.png)

- **Loss**

$\mathcal{L}_{\text{MTP}}^k = \text{CrossEntropy}(P_{2+k:T+1}^k, t_{2+k:T+1}) = -\frac{1}{T} \sum_{i=2+k}^{T+1} \log P_i^k[t_i],$  $\mathcal{L}_{\text{MTP}} = \frac{\lambda}{D} \sum_{k=1}^{D} \mathcal{L}_{\text{MTP}}^k.$

- **MTP in Inference**

  1. 直接把MTP Model头全部删掉，模型变成了一个Predict Next Token的 Main Model。然后部署模型做推理，这个就跟正常LLM模型推理一样。没有什么加速效果。
  2. 保留MTP Model 做self-speculative decoding，这样充分使用多Head预测能力，提升推理加速性能。

  ![](/assets/llm-vlm/Open Source/DeepSeek/_index/09.png)

###  Yarn

Setting:

1. $s$: 40，$\alpha$: 1，$\beta$：32
2. $\sqrt{t} = 0.1\ln(s) + 1$

### FP8 training

![](/assets/llm-vlm/Open Source/DeepSeek/_index/10.png)

1. Fprop

![](/assets/llm-vlm/Open Source/DeepSeek/_index/11.png)

Y=WX+B

W: Master Weight(FP32)->Weight(FP8)

X: input(BF16)->X(FP8)

B: FP32

Y: WX+B(FP32)->Y(BF16)

1. Dgrad

![](/assets/llm-vlm/Open Source/DeepSeek/_index/12.png)

Grad: dL/dX = dL/dY \* dY/dX= dL/dY \* W

dL/dY: OutputGradient(BF16)->dL/dY(FP8)

1. Wgrad

![](/assets/llm-vlm/Open Source/DeepSeek/_index/13.png)

dL/dW = dL/dY \* dY/dW= dL/dY \* X

1. Optimizer: BF16->FP32

## [DeepSeek R1 (22 Jan 2025)](https://arxiv.org/pdf/2501.12948)

参考：https://zhuanlan.zhihu.com/p/20844750193、

https://mp.weixin.qq.com/s/N9N7R-r_l6sBL2fsRXRGAw

![](/assets/llm-vlm/Open Source/DeepSeek/_index/14.png)

### R1-Zero

![](/assets/llm-vlm/Open Source/DeepSeek/_index/15.png)

**与通用聊天或写作请求不同，推理问题可以通过自动化方式进行验证或标注**。

训练后的DeepSeek-R1-Zero 有强大的推理能力，并能够自主发展出意想不到且强大的推理行为，但在可读性差和语言混杂等方面存在困难。

### DeepSeek-R1

![](/assets/llm-vlm/Open Source/DeepSeek/_index/16.png)

1. 冷启动：为了防止基础模型在强化学习训练的初期阶段出现不稳定的冷启动问题，对于 DeepSeek-R1，构建并收集了一小部分长链推理（CoT）数据，以微调模型作为初始的 RL 行为者。

数据收集方法：使用少量示例提示（few-shot prompting）来提供长链推理作为示范，直接提示模型生成详细的答案，并进行反思和验证收集 DeepSeek-R1-Zero 输出的可读格式，并通过人工标注者进行后处理以改进结果。

![](/assets/llm-vlm/Open Source/DeepSeek/_index/17.png)

1. 推理导向的强化学习

![](/assets/llm-vlm/Open Source/DeepSeek/_index/18.png)

1. 拒绝采样与监督微调

拒绝采样：https://zhuanlan.zhihu.com/p/3907736367

![](/assets/llm-vlm/Open Source/DeepSeek/_index/19.png)

1. 通用场景强化学习

![](/assets/llm-vlm/Open Source/DeepSeek/_index/20.png)

#### DeepSeek-R1知识蒸馏：将推理能力赋予小型模型

![](/assets/llm-vlm/Open Source/DeepSeek/_index/21.png)
