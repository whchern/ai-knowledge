---
title: "Flash Attention"
order: 1
updated: 2025-09-22
---

## 总起

Flash Attention: Fast and Memory Efficient Exact Attention with IO-Awareness

1. **Fast（with IO-Awareness）**，计算快。在Flash Attention之前，也出现过一些加速Transformer计算的方法，这些方法的着眼点是“减少计算量FLOPs”，例如用一个稀疏attention做近似计算，而Flash attention没有减少总的计算量，其指出：**计算慢的卡点不在运算能力，而是在读写速度上**。因此Flash Attention通过降低对显存（HBM）的访问次数来加快整体运算速度，这种方法又被称为IO-Awareness。Flash Attention通过分块计算（tiling）和核函数融合（kernel fusion）来降低对显存的访问。
2. **Memory Efficicent**，节省显存。在标准attention场景中，forward时我们会计算并保存N\*N大小的注意力矩阵；在backward时我们又会读取它做梯度计算，这就给硬件造成了$O(N^2)$的存储压力。在Flash Attention中，则避开了这点，使得存储压力降至$O(N)$。
3. **Exact Attention**，精准注意力。之前的办法会采用类似于“稀疏attention”的方法做近似虽然能减少计算量，但算出来的结果并不完全等同于标准attention下的结果。Flash Attention则完全等同于标准attention的实现方式。

## V1

#### Attention计算中的计算与内存限制

假设采用的硬件为A100-40GB SXM，同时采用混合精度训练（计算和存储都是fp16形式的，一个元素占用2byte）

硬件计算强度为：$\frac{\pi}{\beta} = \frac{312\times 10^12}{1555\times 10^12}=201 \,\, \text{FLOPs/Bytes}$

## V2


---

## Reference

1. [图解大模型计算加速系列：FlashAttention V1，从硬件到计算逻辑](https://zhuanlan.zhihu.com/p/669926191)
2. [图解大模型计算加速系列：Flash Attention V2，从原理到并行计算](https://zhuanlan.zhihu.com/p/691067658)
