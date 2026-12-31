---
title: "LLAVA"
order: 2
updated: 2025-08-06
---

LLaVA直接使用简单的线性层将视觉特征映射为文本特征，在一系列的多模态任务上取得了很好的效果。

## LLaVA：[Visual instruction tuning](https://arxiv.org/pdf/2304.08485)

### 模型结构：

![](/assets/QeVAbouAkoPuVuxfB5ac0Zf1nMb.png)

LLaVA直接使用一个MLP层将冻结的视觉编码器的特征转化为文本特征，再送入LLM处理.

LLaVA 的训练目标为 LM:


$$p(\mathbf{X}_a \mid \mathbf{X}_v, \mathbf{X}_{\text{instruct}}) = \prod_{i=1}^L p_\theta(x_i \mid \mathbf{X}_v, \mathbf{X}_{\text{instruct},&lt;i}, \mathbf{X}_{a,&lt;i}),$$


即基于当前图像、历史指令、历史回答预测新一轮的回答。整个训练过程包含两步：

1. 固定 Vision Encoder 和 LLM，预训练 Projection $\mathbf{W}$ 以实现图像和文本模态对齐；
2. 放开 LLM，进行端到端的训练。

## LLaVA-1.5：[Improved baselines with visual instruction tuning](https://arxiv.org/pdf/2310.03744)


LLaVA-1.5的训练框架和流程与LLaVA基本一致，但利用更多样的训练数据取得了较好的实验效果，并且使用AnyRes方法增强模型对高分辨率数据的处理能力。
**LLaVA1.5的改进：**
1. Projector由原来的一层变为2层;
2. 将高分辨率数据分块后依次送入视觉编码器，以提升模型对细节的处理能力;
3. 对于期望回复的长短进行明确的指令提示，以使模型更好地处理自然会话与简短回复的场合;
4. 使用了更多样化的数据进行训练;


![](/assets/GhrYbRW8PoewaYx0lvXcjdevnqd.png)


- <strong>AnyRes(Any resolution)方法:</strong>AnyRes 技术可以将高分辨率图像自然地分解为多个 预训练的 ViT 能够处理的图像，并将其组合为一个拼接的序列。这一技术可以自然地泛化到视频表示（由多个帧组成），从而使仅在图像上训练的 LLaVA-Next 模型在视频任务上表现出色。

  - <strong>[#MARK#]：</strong>改处理方式是否可以用于VLA，通过不同split下的path，让模型在关注全局的同时通过任务指令关注局部的物品/信息。

  ![](/assets/PnbSbAck0oTsqfxwmJWcLbuMnGe.png)

  ![](/assets/KyKvbLi3mo1EppxK7DUcuPF0neb.png)

  - **长度泛化：从多帧到长视频**在旋转位置嵌入（RoPE）中实现的线性扩展，LLaVA-NeXT 中采用了类似的扩展方法。例如，通过引入一个缩放因子 2，有效地将模型的 "max_token_length" 容量翻倍，使其能够处理最多 8192 个 token 的序列。借助此技术，LLaVA-NeXT 能够处理最多 56 帧视频，每帧包含$12\times 12$个 token。
  
    ![](/assets/JSDSbrOXaogQqJxTExjc8ZYBnBZ.png)

## LLaVA-NeXT: [Improved reasoning, OCR, and world knowledge](https://llava-vl.github.io/blog/2024-01-30-llava-next/)

LLaVA-NeXT是LLaVA-1.5的改进版本，提升了模型在分辨率、OCR、对话、推理方面的能力。

**LLaVA1-NeXT的改进：**

LLaVA-NeXT的技术和LLaVA-1.5基本一致，改进如下：

1. 放大图像的分辨率，并使用AnyRes技术进行处理；
2. 扩充了高质量的指令数据；
3. 使用了最新的开源LLM模型。

## LLaVA-OneVision：[LLaVA-OneVision: Easy Visual Task Transfer](https://arxiv.org/pdf/2408.03326)

LLaVA-OneVision是LLaVA-NeXT的改进版本，可以支持单图像、多图像、视频的输入。

**LLaVA1-OneVision的改进：**

1. 使用了更多样化的数据。之前LLaVA系列一直走的是轻量级数据的路线，直到LLaVA-NeXT，微调的样本量也没有超过1M。但是这个量级被LLaVA-OneVision终结了，LLaVA-OneVision使用了～9M的微调样本量。此外，LLaVA-OneVision还同时支持单图像、多图像、视频的输入：LLaVA-OneVision的训练流程分为“2”步：

   ![LLaVA-OneVision方法框架](/assets/WIRcb5C7mobThNxMtkCcektjnOd.png)

   1. 训练projector，使文本-图像对齐；然后进行High-Quality Knowledge Learning， 使用高质量的新数据微调模型；
   2. 指令微调，先在单个图像的数据上微调，再在视频、单个图像、多个图像的数据上微调。


1. 由于训练数据里包含高清的图像、多帧的视频，所以LLaVA-OneVision通过插值的方式减少token的数量：

   ![LLaVA-OneVision中的AnyRes同之前的AnyRes对比](/assets/RoaqbUA7Boig1mxXdYcc2PmLn9c.png)
