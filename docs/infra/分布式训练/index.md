---
title: "分布式训练"
order: 3
updated: 2025-09-24
---

## 不同精度对内存的占用

- fp32精度，一个参数需要32 bits, 4 bytes
- fp16精度，一个参数需要16 bits, 2 bytes
- int8精度，一个参数需要8 bits, 1 byte
- 混合精度（fp16/32）训练，模型参数和激活值是以fp16的格式进行保存，前向和反向传播中也使用fp16的权重和激活值进行计算。然而为了在反向传播结束时有效地计算和参数更新，保证梯度更新的正确（混合精度训练fp16会有一个大的累积舍入误差，例如大的浮点数+小的浮点数，会体现不出来），通常会同时拷贝一份fp32的参数权重和优化器状态(包括动量估计+梯度方差)。

  > 即混合精度使用Adam优化算法，需要保存以下状态信息：
  > 
  > Fp16的参数、梯度（2 +2 内存消耗）
  > 
  > Fp32的参数、动量、方差（4 +4 +4 内存消耗）
  > 
  > 一个参数为4的模型，混合精度训练需要占用4倍的模型参数内存大小，全float32需要4倍的模型参数内存大小（不需要参数备份），若梯度使用Fp32混合精度会略高

## 显存占用

模型训练时显存存储主要分为两大块：**Model States**和**Residual States**

1. <strong>Model States（ZeRO-DP主要是优化）</strong>Model States指和模型本身息息相关的，必须存储的内容，具体包括：

   - **optimizer states**：Adam优化算法中的momentum和variance
   - **gradients**：模型梯度
   - **parameters**：模型参数
2. **Residual States**

Residual States指并非模型必须的，但在训练过程中会额外产生的内容，具体包括：

- **activation**：激活值。在backward过程中使用链式法则计算梯度时会用到。有了它算梯度会更快，但它不是必须存储的，因为可以通过重新做Forward来算它。
- **temporary buffers**: 临时存储。例如把梯度发送到某块GPU上做加总聚合时产生的存储。
- **unusable fragment memory**：无法使用的碎片化的存储空间。虽然总存储空间是够的，但是如果取不到连续的存储空间，相关的请求也会被fail掉。对这类空间浪费可以通过内存整理来解决。


> **在整个训练中，有很多states并不会每时每刻都用到，举例来说**
> 
> - Adam优化下的optimizer states只在最终做update时才用到
> - 数据并行中，gradients只在最后做AllReduce和updates时才用到
> - 模型参数只在做forward和backward的那一刻才用到

## 训练时间(不考虑分布式训练策略)

训练一个模型需要多久本质上是由**需要多久完成计算**以及**计算的速度**决定的

1. 总运算量（FLOPs)：一个广泛的估算方式是Chinchilla团队的缩放法制。对于一个自回归的Transformer模型，从头开始预训练（Pre-training）的总计算量是$6\times N \times D$，其中N是模型的参数量，D是训练数据的Token数量。

> 假设在一个高质量的1T（1万亿）Tokens数据集上预训练一个7B模型，总运算量约为：
> 

$$6\times(7\times 10^9)\times (1\times 10^{12})= 4.2\times 10^{22} \,\, \text{FLOPs}$$

> 

> 对于微调（Fine-Tuning）任务，计算量则小得多，假设使用一个包含10B（100亿）Tokens的数据集进行微调，并训练一个1epoch，运算量为：
> 

$$6\times(7\times 10^9)\times (1\times 10^{10})= 4.2\times 10^{20} \,\, \text{FLOPs}$$

> 

1. 硬件算力与训练时长：训练时长=总运算量/(每秒有效运算次数)

   - 每秒有效运算次数取决于硬件理论峰值算力和实际计算效率

> 以NVIDIA A100 (80GB, SXM)为例，其BF16的理论峰值算力是312TFLOPs/s（每秒312万亿次浮点数），由于通信，I/O等开销，实际计算效率，即浮点数的利用率（MFU），通常只能达到理论峰值的30%\~50%。
> 
> 以40%MFU估算，单卡A100有效算力为：
> 

$$312 \,\, \text{TFLOPs/s} \times 40\% \approx 125 \,\, \text{TFLOPs/s} = 1.25 \times 10^{14} \,\, \text{FLOPs/s}$$

> 
> 
> 则8卡微调有效算力是：
> 

$$8\times 125 \,\, \text{TFLOPs/s} = 1000 \,\, \text{TFLOPs/s} = 1\times 10^{15} \,\, \text{FLOPs/s}$$

> 
> 
> 最终训练时长估算为：
> 

$$(4.2 \times 10^{20}\,\, \text{FLOPs}) / (1\times 10^{15} \,\, \text{FLOPs/s}) = 4.2 \times 10^5 \,\, \text{s}$$

> 
> 

$$420,000 \,\, \text{s} = 4.86 \,\, \text{day}$$

>
