---
title: "Flamingo"
order: 0
updated: 2025-08-07
---

## [模型结构](https://arxiv.org/pdf/2204.14198)

1. 模型整体的输入为历史图像和文本，输出为预测的next文本token。
2. Perceiver Resampler以提取**固定数目**的视觉特征；
3. 交叉注意力层以让LLM理解Resampler输出的视觉特征与历史文本特征；
4. 视觉编码器和LLM的参数均固定，Perceiver Resampler和交叉注意力机制为两个需要进行参数学习的模块。

![](/assets/multimodal/Model/Flamingo/01.png)

#### Perceiver Resampler

Perceiver Resampler的作用是将图片/视频转换成固定数目（论文里设为64）的视觉token。为了实现这个目标，Flamingo使用了带可学习queries输入的transformer来实现，该transformer以交叉注意力的形式关注冻结视觉编码器输出的特征。Perceiver Resampler的输出为一组固定数目的向量，输出向量的个数与输入可学习queries数目相同（即也为64）。

![](/assets/multimodal/Model/Flamingo/02.png)

#### Cross Attention

Flamingo利用交叉注意力机制使LLM理解Perceiver Resampler提取的视觉token。为了使模型的训练过程更加稳定以及 **提高跨模态对齐能力** 和 **减少无关视觉信息对语言流的干扰**，Flamingo采用了gated交叉注意力机制，即**自适应控制视觉 token 对语言 token 表示的影响强度**。

**[#MARK#]**：门控这种方式也是做视觉特征筛选的一种选择。

![](/assets/multimodal/Model/Flamingo/03.png)
