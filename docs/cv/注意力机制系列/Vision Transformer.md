---
title: "Vision Transformer"
order: 0
updated: 2025-08-06
---

## VIT

### 模型结构

![](/assets/cv/注意力机制系列/Vision Transformer/01.gif)


### Patch Embeddings

标准 Transformer 使用一维标记嵌入序列 (Sequence of token embeddings) 作为输入。为处理 2D 图像，将图像 $x \in \mathbb{R}^{H \times W \times C}$ reshape 为一个展平 (flatten) 的 2D patches 序列$x_p \in \mathbb{R}^{N \times (P^2 \cdot C)}$，其中 $(H, W)$ 为原始图像分辨率，$C$ 是原始图像通道数 (RGB 图像 $C = 3$)，$(P, P)$ 是每个图像 patch 的分辨率，由此产生的图像 patch 数 $N = HW / P^2$ 亦为 Vision Transformer 的有效输入序列长度。

Transformer 在其所有层中使用恒定的隐向量 (latent vector) 大小 $D$，将图像 patches 展平，并使用可训练的线性投影 (FC 层) 将维度 $P^2 \cdot C$ 映射为 $D$ 维，同时保持图像 patches 数 $N$ 不变（等式 1）。

上述投影输出即图像块嵌入 (Patch Embeddings)（本质就是对每一个展平后的 patch vector $x_p \in \mathbb{R}^{N \times (P^2 \cdot C)}$ 做一个线性变换 / 全连接层 $E \in \mathbb{R}^{(P^2 \cdot C) \times D}$，由 $P^2 \cdot C$ 维降维至 $D$ 维，得到 $x_p E \in \mathbb{R}^{N \times D}$），好比于 NLP 中的词嵌入 (Word Embeddings)。

> 例如输入图片大小为$224\times 224$，将图片分为固定大小的patch，patch大小为$16\times 16$，则每张图像会生成$224\times 224/(16\times 16)=196$个patch，即输入序列长度为$196$，每个patch维度$16\times 16\times 3=768$，线性投射层的维度为$768\times N (N=768)$，因此输入通过线性投射层之后的维度依然为$196\times 768$，即一共有$196$个token，每个token的维度是$768$。这里还需要加上一个特殊字符cls，因此最终的维度是$197\times 768$。
> 
> 在代码实现中，直接通过一个卷积层来实现。 以ViT-B/16为例，直接使用一个卷积核大小为16x16，步距为16，卷积核个数为768的卷积来实现。通过卷积[224, 224, 3] -> [14, 14, 768]，然后把H以及W两个维度展平即可[14, 14, 768] -> [196, 768]，此时正好变成了一个二维矩阵，正是Transformer想要的。


### Position Embeddings

VIT 论文提供了以下多种位置编码方式：


1. **无位置嵌入**
2. **1-D 位置嵌入 (1D-PE)**：考虑把 2-D 图像块视为 1-D 序列
3. **2-D 位置嵌入 (2D-PE)**：考虑图像块的 2-D 位置 (x, y)
4. **相对位置嵌入 (RPE)**：考虑图像块的相对位置


实际实验结果表明，不管使用哪种位置编码方式，模型的精度都很接近，甚至不适用位置编码，模型的性能损失也没有特别大。ViT 则采用**标准可学习/训练的 1-D 位置编码嵌入。**

![](/assets/cv/注意力机制系列/Vision Transformer/02.png)


## Swin-Transformer

### Path Embedding 

- Swin Transformer使用了类似卷积神经网络中的层次化构建方法（Hierarchical feature maps），比如特征图尺寸中有对图像下采样4倍的，8倍的以及16倍的，这样的backbone有助于在此基础上构建目标检测，实例分割等任务。而在之前的Vision Transformer中是一开始就直接下采样16倍，后面的特征图也是维持这个下采样率不变。
- 在Swin Transformer中使用了Windows Multi-Head Self-Attention(W-MSA)的概念，比如在下图的4倍下采样和8倍下采样中，将特征图划分成了多个不相交的区域（Window），并且Multi-Head Self-Attention只在每个窗口（Window）内进行。相对于Vision Transformer中直接对整个（Global）特征图进行Multi-Head Self-Attention，这样做的目的是能够减少计算量的，尤其是在浅层特征图很大的时候。这样做虽然减少了计算量但也会隔绝不同窗口之间的信息传递，所以在论文中作者又提出了 Shifted Windows Multi-Head Self-Attention(SW-MSA)的概念，通过此方法能够让信息在相邻的窗口中进行传递。

![](/assets/cv/注意力机制系列/Vision Transformer/03.png)

### 算法流程

![](/assets/cv/注意力机制系列/Vision Transformer/04.png)

1. 首先将图片输入到Patch Partition模块中进行分块，即每4x4相邻的像素为一个Patch，然后在channel方向展平（flatten）。假设输入的是RGB三通道图片，那么每个patch就有4x4=16个像素，然后每个像素有R、G、B三个值所以展平后是16x3=48，所以通过Patch Partition后图像shape由`[H, W, 3]`变成了`[H/4, W/4, 48]`。然后在通过Linear Embeding层对每个像素的channel数据做线性变换，由48变成C，即图像shape再由`[H/4, W/4, 48]`变成了`[H/4, W/4, C]`。其实在源码中Patch Partition和Linear Embeding就是直接通过一个卷积层实现的。
2. 然后就是通过四个Stage构建不同大小的特征图，除了Stage1中先通过一个Linear Embeding层外，剩下三个stage都是先通过一个Patch Merging层进行下采样。然后都是重复堆叠Swin Transformer Block，W-MSA结构与SW-MSA结构将被成对使用的，先使用一个W-MSA结构再使用一个SW-MSA结构。
3. 最后对于分类网络，后面还会接上一个Layer Norm层、全局池化层以及全连接层得到最终输出。图中没有画，但源码中是这样做的。

### Path Merging

- Merge的好处是可以增大感受野

![](/assets/cv/注意力机制系列/Vision Transformer/05.png)

### MSA

1. W-MSA, Windows Multi-head Self-AttentionWindows Multi-head Self-Attention（W-MSA）模块是为了减少计算量。ViT中的MSA是所有像素之间进行Self-Attention计算，而W-MSA只有再同一个(7\*7大小)窗口内的像素之间计算Self-Attention。M代表每个窗口（Windows）的大小

   ![](/assets/cv/注意力机制系列/Vision Transformer/06.png)
2. SW-MSA, Shifted Windows Multi-Head Self-Attention

采用W-MSA模块时，只会在每个窗口内进行自注意力计算，所以窗口与窗口之间是无法进行信息传递的。为了解决这个问题，作者引入了SW-MSA模块。

![](/assets/cv/注意力机制系列/Vision Transformer/07.png)


![](/assets/cv/注意力机制系列/Vision Transformer/08.png)


### Relative Position Bias

![](/assets/cv/注意力机制系列/Vision Transformer/09.png)

这个B就是相对位置偏执，是一个可学习的参数。


![](/assets/cv/注意力机制系列/Vision Transformer/10.png)

## Training Task

1.
