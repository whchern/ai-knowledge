---
title: "训练任务"
lastUpdated: "2024-10-11"
---

![](assets/ADfmbcUdtogwrYx0ou7c8vSXnyc.png)

Picture reference: [VLMO: Unified Vision-Language Pre-Training with Mixture-of-Modality-Experts](https://arxiv.org/pdf/2111.02358)

## ITC, Image-Text Contrastive

目的：将相关图像和文本进行对齐

方法：通过对比学习，模型将相似的图像和文本拉进，将不相似的图像文本推远

应用：增强文本和图像之间的关联理解，例如在图像描述和caption生成中。

## ITM, Image-Text Matching

目的：判断一对图像文本是否匹配

方法：模型学习识别图像内容与文本描述的相关性

应用：图像标注，图像描述

## MLM, Maked Language Modeling

目的：在文本中遮盖某些单词或者短语，让模型预测它

方法：这种方法训练模型理解和预测上下文中的单词，有时会扩展到图像中（称为MIM，Masked Image Modeling）。

应用：MLM是自然语言处理中的核心训练任务，用于提高语言理解能力。

## LM, Language Modeling

目的：生成文本

方法：模型基于给定的一系列词语来预测下一个词语，通常可以看作是生成描述（caption）

应用：文本生成，机器翻译
