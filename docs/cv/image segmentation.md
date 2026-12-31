---
title: "image segmentation"
order: 4
updated: 2025-08-18
---

## 图像分类（image classification）

识别图像中存在的内容，如下图，有人（person）、树（tree）、草地（grass）、天空（sky）

![](/assets/KCDgb1ueYoZYmQx9YEacq2gQnzf.png)

## 目标检测（object detection）

识别图像中存在的内容和检测其位置，如下图，以识别和检测人（person）为例：

![](/assets/OQ0Vb0fiuoysIsxzaH8c6HbrnsM.png)

## 语义分割（semantic segmentation）

对图像中的每个像素打上类别标签，如下图，把图像分为人（红色）、树木（深绿）、草地（浅绿）、天空（蓝色）标签。

![](/assets/ShAxbjfsGoGFvGxzS5GcZVtlnOg.png)

## 实例分割（instance segmentation）

目标检测和语义分割的结合，在图像中将目标检测出来（目标检测），然后对每个像素打上标签（语义分割）。对比上图、下图，如以人（person）为目标，语义分割不区分属于相同类别的不同实例（所有人都标为红色），实例分割区分同类的不同实例（使用不同颜色区分不同的人）

![](/assets/XC9KbxWKfoBOcmxqtGxcf41InEb.png)

## 全景分割（panoptic segmentation）

语义分割和实例分割的结合，即要对所有目标都检测出来，又要区分出同个类别中的不同实例。对比上图、下图，实例分割只对图像中的目标（如上图中的人）进行检测和按像素分割，区分不同实例（使用不同颜色），而全景分割是对图中的所有物体包括背景都要进行检测和分割，区分不同实例（使用不同颜色）

![](/assets/KW1Abx8JOoTOyYxICyJcLsSnnwg.png)


## superpixels（超像素）

超像素是一系列像素的集合，这些像素具有类似的颜色、纹理等特征，距离也比较近。用超像素对一张图片进行分割的结果见下图，其中每个白色线条区域内的像素集合就是一个超像素。需要注意的是，超像素很可能把同一个物体的不同部分分成多个超像素。

![](/assets/AewSbI8hzollKXxBBEScN01tnHb.png)

## LOSS

### Facol loss

Focal Loss使模型可以更"放松"地预测事物，而无需80-100％确信此对象是“某物”。Focal loss适用于样本不平衡的情况。特别是在“对象检测”的情况下，大多数像素通常都是背景，图像中只有很少数的像素具有我们感兴趣的对象。

Cross Entropy:


$$\text{CE}(p, y) = \begin{cases} -\log(p) & \text{if } y = 1 \\-\log(1 - p) & \text{otherwise.}\end{cases}$$


$$p_t = \begin{cases} p & \text{if } y = 1 \\1 - p & \text{otherwise},\end{cases}$$


Facol loss:


$$\text{FL}(p_t)=-\alpha_t(1-p_t)^{\gamma}log(p_t)$$


![](/assets/NNiMbE1jgoxOL8xMojtcl9BInsb.png)

当使用$\gamma> 1$的Focal Loss可以减少“分类得好的样本”或者说“模型预测正确概率大”的样本的训练损失，而对于“难以分类的示例”，比如预测概率小于0.5的，则不会减小太多损失。因此，在数据类别不平衡的情况下，会让模型的注意力放在稀少的类别上，因为这些类别的样本见过的少，比较难分。

### Dice loss

dice系数是一种集合相似度度量函数，通常用于计算两个样本的相似度：


$$s = \frac{2|X \cap Y|}{|X| + |Y|}\in [0,1]$$


Dice loss:


$$d = 1-\frac{2|X \cap Y|}{|X| + |Y|}$$


$|X\cap Y|$近似为预测图与 GT 分割图之间的点乘，并将点乘的元素结果相加:


$$|X \cap Y| = \begin{bmatrix}0.01 & 0.03 & 0.02 & 0.02 \\0.05 & 0.12 & 0.09 & 0.07 \\0.89 & 0.85 & 0.88 & 0.91 \\0.99 & 0.97 & 0.95 & 0.97\end{bmatrix}*\begin{bmatrix}0 & 0 & 0 & 0 \\0 & 0 & 0 & 0 \\1 & 1 & 1 & 1 \\1 & 1 & 1 & 1\end{bmatrix}=\begin{bmatrix}0 & 0 & 0 & 0 \\0 & 0 & 0 & 0 \\0.89 & 0.85 & 0.88 & 0.91 \\0.99 & 0.97 & 0.95 & 0.97\end{bmatrix}\rightarrow7.41$$


dice loss 比较适用于样本极度不均的情况，一般的情况下，使用 dice loss 会对反向传播造成不利的影响，容易使训练变得不稳定.

直接采用 dice-coefficient 或者 IoU 作为损失函数的原因，是因为分割的真实目标就是最大化 dice-coefficient 和 IoU 度量. 而交叉熵仅是一种代理形式，利用其在 BP 中易于最大化优化的特点.

另外，Dice-coefficient 对于类别不均衡问题，效果可能更优. 然而，类别不均衡往往可以通过简单的对于每一个类别赋予不同的 loss 因子，以使得网络能够针对性的处理某个类别出现比较频繁的情况. 因此，对于 Dice-coefficient 是否真的适用于类别不均衡场景，还有待探讨.

## [Segment Anything Model, SAM](https://arxiv.org/pdf/2304.02643)

refer:

https://blog.csdn.net/qq_45752541/article/details/130023322

https://blog.csdn.net/qq_36104364/article/details/133101952

https://blog.csdn.net/Bug_Oreo/article/details/136511601

![](/assets/D3Q5bb5wnogvLFxa86QcqLAunwk.png)

SAM论文三个组成部分：

- 可提示的分割任务，可实现零样本泛化。

  - **在给定任何分割提示下返回一个有效的分割掩码。使用提示分割任务作为训练前的目标，并通过提示工程来解决一般的下游分割任务。**
- 模型架构。

  - **一个强大的图像编码器(image encoder)计算图像嵌入，一个提示编码器(prompt encoder)嵌入提示，然后将两个信息源组合在一个轻量级掩码解码器(lightweight mask decoder)中来预测分割掩码**。编码器的分离使得相同的图像嵌入可以用不同的提示被重用。
  - 为了使SAM感知到歧义，设计为：**一个提示预测多个mask**，允许SAM自然地处理歧义，比如衬衫和人的例子。
  
    ![](/assets/Se3Qb6HG6oIJ4CxtVQ3cWg23nhg.png)
  
    - Image encoder: MAE pre-trained Vision Trainsformer(ViT)
    - Prompt encoder:输入prompt类型：离散类：点，框，文本；稠密类：掩码点，框使用位置编码，文本使用clip文本编码器，两者求和；掩码通过卷积编码与图像embedding进行element-wise相加。
    - Mask decoder: Transformer decoder blockUpsample the image embedding->MLP maps->output token to a dynamic linear classifier->computes  the mask foreground probability at each image location.
    
      ![](/assets/TdD3bZRoho3nd1xazs2cDn4Jnzc.png)
    
      - prompt self-attention and cross-attention in two directions:
    
      1. Prompt-to-image embedding
      2. Image-to-prompt embedding
    - Resolving ambiguity
    
      - 一个输入输出多个mask(3个是最普及的，whole，part，subpart)，只梯度回传最小损失的mask(排序通过置信值，estimated IoU)
    - Focal loss和dice loss的线性组合
- 为任务和模型提供支持的数据集。

  - 与model in the loop的数据集注释共同开发模型。分三个阶段：辅助手动、半自动和全自动。在第一阶段，SAM协助注释器对掩码进行注释，类似于经典的交互式分割设置。在第二阶段，SAM可以通过提示可能的对象位置来为对象子集自动生成掩码，注释器专注于对其余对象的注释，帮助增加掩码的多样性。在最后一个阶段，用一个规则的前景点网格提示SAM，平均每张图像产生100个高质量的掩模。

  1. Assisted-manual stage
  2. Semi-automatic stage
  3. Fully automatic stage

## [SAM 2](https://ai.meta.com/research/publications/sam-2-segment-anything-in-images-and-videos/)

refer:

https://zhuanlan.zhihu.com/p/718534459

环境：https://blog.csdn.net/qq_42589613/article/details/140971097

使用：https://blog.csdn.net/qq_42589613/article/details/140989837

https://zhuanlan.zhihu.com/p/718837190

![](/assets/ZuqxbpMh2ohebTxXYLFc6Nsin7K.png)


### 模型结构

![](/assets/ZqhubEIdzoHGoExXJEBcSA9HnPb.png)

#### 图像编码器（image encoder）

[Hiera: A Hierarchical Vision Transformer without the Bells-and-Whistles](https://arxiv.org/pdf/2306.00989)

![](/assets/TR0JbPG0roVwdHx5C93ctv81n7e.png)

使用Hiera 预训练的分层图像编码器——这种分层结构允许在解码过程中使用多尺度特征。

#### 提示编码器和掩码解码器（prompt encoder）

SAM 2 的提示编码器与 SAM 的第一个版本的提示编码器相同。掩码解码器也与 SAM 的第一个版本相似，但具有一些特定功能。

原始的 SAM 假设在给定正面提示（`positive prompt`）的情况下总是有一个有效的对象可以进行分割，但新版本的 SAM 也支持可提示的视频分割任务——在这个任务中，目标对象可能不会出现在某些帧上。为了处理这类特殊情况，增加了一个额外的 Head 来预测目标对象是否存在于当前帧上。新的掩码解码器还使用了来自分层图像编码器的`Skip Connection`——这对于获取高精度掩码解码所需的高分辨率上下文信息是必要的。

#### 记忆编码器（memory encoder）

记忆编码器通过卷积模块对输出掩码进行下采样，并将其与图像编码器的帧嵌入进行逐元素相加。轻量级的卷积层用于信息融合。

#### 记忆库（memory bank）

记忆库用于存储关于目标对象先前预测的信息。记忆库采用FIFO（先进先出）队列来存储最多 N 个最近帧和 M 个提示帧的记忆——这两组记忆都以空间特征图的形式存储。除了这些空间特征图，记忆库还存储一个对象指针列表——这些是轻量级的向量，用于待分割对象的高级语义表示。这些向量是基于每帧的掩码解码器输出 Token 产生的。

#### 记忆注意力（memory attention）

根据过去的frame 特征来condition 当前帧的特征，并新的提示来做预测。具体的，堆叠L个Transformer，第一个以当前帧的图像编码为输入。每个块先执行自注意，然后是对存储在Memory bank中 的memory of  (prompted/unprompted) frames 和 object pointers 的交叉注意，然后是一个MLP。

## [Recognize Anything Model, RAM](https://arxiv.org/pdf/2306.03514)

### [Tag2Text：Guiding Vision-Language Model via Image Tagging](https://arxiv.org/pdf/2303.05657)

![](/assets/Gi2lbB3gToQZT9xe8htctjqNnid.png)

Tag2Text是一种视觉语言预训练（Vision Language Pretrain, VLP）框架。在该框架中，<strong>通过对视觉语言模型（Vision-Language Models）引入图片标记（images tagging）任务来指导模型学习更好的视觉-语言特征。</strong>图片标记，类似于给一个图片打个多个与图片有关的label，有点像多label分类。

![](/assets/ElqBb8BMsot1KuxC0nEc4bJfnYg.png)

之前的Tagging方法（OSCAR [32]、VIVO [21]、VinVL [61]）遵循的是基于检测器的范式。通过使用目标 tags 作为锚点来简化图片和文本之间的语义对其。这些方法通过一个检测器来提取图片特征，并送进多模态交互模块中进行学习。这种情况下检测器参数都是冻住的（如果梯度优化检测性能就会骤降），所以检测器不能优化，导致检测器性能会制约视觉-语言特征的学习。

Tag2Text提出了用图片标记来作为视觉语音预训练的多任务，有两个关键问题：数据和网络结构。
