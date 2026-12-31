---
title: "InternVL"
order: 3
updated: 2025-08-07
---

## [InternVL](https://arxiv.org/pdf/2312.14238): Scaling up Vision Foundation Models and Aligning for Generic Visual-Linguistic Tasks

### 模型结构

InternVL可以看成是BLIP-2的改进，主要改进体现在以下两个方面：

1. InternVL使用QLLaMA替代Q-Former，精简了模型框架，并进一步减小了多模态之间的gap。QLLaMA是使用LLaMA的权重作为初始化的，可以使vision encoder InternViT的特征表示和LLM更接近。
2. 增加了vision encoder和跨模态转换器（QLLaMA）的体量。

![](/assets/multimodal/Model/InternVL/01.png)

#### InternViT-6B

1. 结构与VIT相似
2. 在提取特征表征时，使用的是attention pooling，而非直接通过cls head提取.
3. 参数规模：ViT通常参数量较小，而InternViT的参数量显著增加到6B（60亿），在处理高分辨率图像和复杂任务时具有更强的能力。
4. 分辨率处理：ViT通常使用固定分辨率（如224×224），而InternViT通过动态分辨率调整和Pixel Shuffle技术，能够处理不同分辨率的图像，提高模型的灵活性和适应性。
5. 训练策略：在训练过程中，InternViT采用了不同的策略。InternViT直接与LLM对齐，而不是使用传统的文本编码器，这使得InternViT在图文匹配任务中表现更加出色。

#### QLLaMA

QLLaMA使用增加了可学习query和交叉注意力模块的LLaMA。

LLaMA-7B作为QLLaMA的初始化+1B的cross attention权重+长度为96的可学习queries

#### Vicuna-13B

### 训练

![](/assets/multimodal/Model/InternVL/02.png)

![](/assets/multimodal/Model/InternVL/03.png)


## [InternVL 1.5](https://arxiv.org/pdf/2404.16821): How Far Are We to GPT-4V? Closing the Gap to Commercial Multimodal Models with Open-Source Suites

### 模型结构

InternVL花费了大量的力气训练QLLaMA这个中间件，而InternVL1.5则使用简单的MLP作为图像和文本的桥梁。

![](/assets/multimodal/Model/InternVL/04.png)

#### Dynamic High Resolution

1. <strong>高分辨率：</strong>先使用224×224分辨率进行训练，再将分辨率增长到448×448。模型只支持448×448时对应的MLLM为InternViT V1.2；动态448×448是InterViT V1.5;
2. <strong>动态分辨率：</strong>进一步地，将更高分辨率的图片裁剪成448×448的图片块，再依次送入图像编码器InternViT6B里提取特征。为了方便裁剪，首先需要将原始图像的长宽比进行缩放。论文里定义了几个缩放的模版，会将图像按照最合适的模版进行缩放。Thumbnail则直接将原图resize到448×448，做失全图信息的补充。

   1. 例如，800×1300的图像会首先被缩放成896×1344大小的图像，再进行裁剪：input image是800×1300，此时448×2 = 896，448×3=1344，则输入的宽高比最佳是2：3，此时先将input image进行resize到896×1344，然后根据448x448的patch进行不做任何overlap的切割。

   ![](/assets/multimodal/Model/InternVL/05.png)
3. 

#### Pixel Shuffle

## [InternVL 2](https://internvl.github.io/blog/2024-07-02-InternVL-2.0/): Better than the Best—Expanding Performance Boundaries of Open-Source Multimodal Models with the Progressive Scaling Strategy

### 模型结构

InternVL2是对InternVL1.5在更多模态和任务上的扩展，并且提供了一系列大小的模型。

![](/assets/multimodal/Model/InternVL/06.png)

其中训练分为两个阶段，第一阶段训练MLP，第二阶段训练所有模型参数。

## [InternVL 2.5](https://arxiv.org/pdf/2412.05271): Expanding Performance Boundaries of Open-Source Multimodal Models with Model, Data, and Test-Time Scaling

### 模型结构

![](/assets/multimodal/Model/InternVL/07.png)

InternVL2.5在训练流程上分为3个阶段：

1. 训练MLP，然后训练InternViT+MLP；
2. 训练所有参数。

另外，InternVL2.5使用CoT进行了test time scaling，该方法简单有效，能明显提升模型的性能：
