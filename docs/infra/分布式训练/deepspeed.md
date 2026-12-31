---
title: "deepspeed"
order: 1
updated: 2025-09-23
---

DeepSpeed

- Optimizer state partitioning (ZeRO stage 1)
- Gradient partitioning (ZeRO stage 2)
- Parameter partitioning (ZeRO stage 3)

### os + g + p

Ψ 是指模型中的参数数量，*K* 是优化器特定的常数项，例如Adam中*K=12*。（混合精度下，float16是2Byte，adam保存动量，方差，模型备份，$3\times 4$Byte）

![](/assets/TwEBbJjSaoyITjx2id8cFJhtnwg.png)
