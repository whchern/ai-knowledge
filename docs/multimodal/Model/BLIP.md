---
title: "BLIP"
order: 1
updated: 2025-08-07
---

BLIP是一系列开源的多模态大模型。该系列的技术路线从无差别“拼接”不同模态及任务的模型，演变为以LLM为核心、将视觉特征转化为文本token的多模态模型。


## Bootstrapping算法

\>>>[参考](https://zhuanlan.zhihu.com/p/107978939)&lt;&lt;&lt;

![](/assets/D0smbZ09BoBCBtx41ftcvD1onse.png)

Bootstrapping算法就是利用有限的样本经由多次重复抽样，建立起足以代表母体样本分布之新样本，在机器学习中解决了样本不足的问题。

## **BLIP,** [**Bootstrapping Language-Image Pre-training**](https://arxiv.org/pdf/2201.12086)

Bootstrapping 指的是利用 Captioner-Filter 机制来生成文本标注：Captioner 生成标注，Filter 去除标注中的噪声，从而得到更准确的标注，提高数据的质量和数量。Captioner-Filter 机制可以看作是一种 Bootstrapping 的过程，因为它利用已有数据进行采样以生成更多的数据，并且不断地通过过滤来提高数据的质量。

![](/assets/JpFFbJj86ogGIrxIGlpc44FxnPb.png)


![](/assets/XuiJbVfbio6z4xxfPyWcSqItnGd.gif)

BLIP提出时，视觉语言预训练 (Vision-Language Pre-training, VLP)存在问题：

- 模型角度：大多数方法都是基于**编码器模型 (encoder-based model)** 或**编码器 - 解码器模型 (encoder-decoder models)**，前者难以完成文本生成任务，后者无法完成图像文本检索任务，这两项任务无法兼顾；
- 数据角度：以 CLIP 为代表的方法都是从互联网上收集海量图像 - 文本对作为样本进行预训练，这些带噪声的文本作为监督信号显然不是最优解；

### 模型结构

<strong>[#MARK#]</strong>这种添加Decoder的方式可以作为插件用于构建扩散模型显示输出VLA小脑状态的思维文本的模块。

![](/assets/HJNUbCsSfoQ0imxbci4ckMhhnFN.png)


#### **编码器 - 解码器的多模态混合结构 (Multimodal mixture of Encoder-Decoder, MED)**

https://blog.csdn.net/m0_51976564/article/details/134356373?spm=1001.2014.3001.5506

1. MED：两个单模态编码器、一个以图像为基础的**文本编码器**和一个以图像为基础的**文本解码器**

   - **单模态编码器lmage Encoder**：基于 transformer 的 ViT 的架构，将输入图像分割为多个的 patch 并将它们编码为一系列 Image Embedding，并使用`[CLS]`token 来表示全局的图像特征。lmage Encoder 用来提取图像特征做**对比学习**；
   - **单模态编码器 Text Encoder**：基于 BERT 的架构，将 `[CLS]` token 加到输入文本的开头以总结句子。Text Encoder 用来提取文本特征做**对比学习**；
   - **以图像为基础的编码器 Image-grounded text encoder**：在 Text Encoder 的 self-attention 层和前馈网络之间添加一个 **交叉注意** (cross-attention, CA) 层用来注入视觉信息，还将`[Encode]`token 加到输入文本的开头以标识特定任务。Image-grounded text encoder 用来**提取文本特征并将其和图像特征对齐，相当于 CLIP 中更精细化的 Text - Image 对齐；**
   
     > Image-grounded text decoder 生成的文本描述是针对图像特征和文本特征的特定描述，更加精炼。这里其实就已经是 Captioner 的雏形了，下文的 Captioner 也是基于训练完成的 Image-grounded text decoder 再进行的优化和微调。
   - **以图像为基础的解码器 Image-grounded text decoder**：将 Image-grounded text encoder 的 self-attention 层换成 **causal self-attention** 层，还将 `[Decode]`token 和 `[EOS]` token 加到输入文本的开头和结尾以标识序列的开始和结束。Image-grounded text decoder 用来生成符合图像和文本特征的文本描述；

### 预训练任务

1. **图文对比损失 (Image-Text Contrastive Loss, ITC)**：ITC 用于训练 lmage Encoder 和 Text Encoder，通过对比学习对齐图像和文本的特征空间。具体方法是最大化正样本图像 - 文本对的相似度且最小化负样本图像 - 文本对的相似度，从映射的角度讲就是将语义相关的图像 - 文本对映射到空间中的相邻点且语义不相关的图像 - 文本对映射到不相邻的点。这里还使用了 **ALBEF 中的动量编码器**，目的是**产生一些伪标签以辅助模型**的训练；

**[#MARK#]**：**ALBEF 中的动量编码器**这种方式是否有益于caption的训练的构建。

1. **图文匹配损失 (Image-Text Matching Loss, ITM)**：ITM 用于训练 Image-grounded text encoder，通过学习图像 - 文本对的联合表征实现视觉和语言之间的细粒度对齐。<strong>具体方法是通过一个二分类任务，预测图像文本对是正样本还是负样本。</strong>这里还使用了 ALBEF 中的 hard negative mining 技术以更好地捕捉负样本信息；

   > ITM 与 ITC 并不一样，ITC 虽然也对齐了图像和文本的特征空间，但并没有显式地区分正负样本，主要是用于评价图像和文本的匹配情况，给出任意输入图像 - 文本对的相似度。而 ITM 则是通过计算样本的损失达到区分正负样本的目的，激励正样本的图像和文本使其更加匹配。
2. **语言建模损失 (Language Modeling Loss, LM)**：LM 用于训练 Image-grounded text decoder，实现生成图像的文本描述任务。具体方法是通过优化交叉熵损失函数，训练模型以自回归的方式最大化文本的概率。这里还使用了 0.1 的标签平滑计算损失；

## [BLIP-2](https://arxiv.org/pdf/2301.12597)

### 模型结构

![](/assets/Ny6zbw8FiolbEtx7ZD5c0miynRd.png)

Q-Former包含2个transformer，以Q-Former-Image、Q-Former-Text来表示这两个transformer。并以交叉注意力的形式关注另外一个冻结的image encoder提取的视觉特征。

Q-Former-Image的输入是一组可学习的query向量，这些可学习的queries经过Q-Former-Image后提取到的特征便为文本关注的视觉特征（query通过SA(self attention)进行自我交互（让每个token学习自己应该关注什么），学习从图片里边提取哪些token；通过CA(cross attention)和图像特征进行交互，进行decoder，同时和文本分支的SA共享权重，实现了和文本进行交互。），需要以下三种损失进行学习：

1. **Image-Text Contrastive Learning (ITC)**，Q-Former-Image和Q-Former-Text以uni-modal（qurey与文本无交互）的形式训练，鼓励配对的图像和文本对产生较高的相似度。因Q-Former-Image输出多个向量（每个可学习的query输入对应一个输出向量），而Q-Former-Text输出为`[cls]`对应的单个向量，计算相似度时取向量相似度的最大值。
2. **Image-grounded Text Generation (ITG)**, Q-Former-Text以multimodal causal（qurey作为条件引导文本生成）的形式关注Q-Former-Image中的信息，从而更好地生成对应的文本描述。
3. **Image-Text Matching (ITM)**，Q-Former-Text和Q-Former-Image以bidirectional的形式相互关注——学习到融合文本和视觉两个模态的细粒度的匹配信息，匹配分数对Q-Former-Image输出的多个二分类结果进行平均。

- Generative learning：将Q-Former提取的特征对齐到文本模态

![](/assets/DTKfbLu1AoZnXZxPXvmcJ52tnad.png)

使用Q-Former提取视觉特征后，接线性层转化为文本特征就可以送到下游的LLM里，以LM的损失进行训练。根据下游任务的类型，Q-Former即可以condition on text，也可以不condition。

**Q-Former作为信息瓶颈，主动筛选与文本有关系的视觉特征，减轻LLM的负担，更适合精准的感知任务，如细粒度的VQA，图文匹配**

## [InstructBLIP](https://arxiv.org/pdf/2305.06500)

InstructBLIP直接在BLIP-2的基础上利用指令数据和LM损失微调。此外，在InstructBLIP中，Q-Former同时接受图像和指令文本的输入，以提取关注文本信息的图像特征。

![](/assets/KzF5bfWvNoSRG5xuKuicT4dwnPx.png)

## xGen-MM ([BLIP-3](https://arxiv.org/pdf/2408.08872)): A Family of Open Large Multimodal Models

博客参考：https://blog.csdn.net/weixin_40779727/article/details/142019977

### 模型结构

BLIP-2里的Q-Former的结构和训练过程都非常繁琐，而且一二两个阶段的训练损失也不一致。BLIP-3极大地简化了BLIP-2的框架，使用一个简化版的token sampler替代Q-Former，同时统一了不同阶段的训练损失。


![](/assets/Uf0obVXJIoIPrkx9xsEcxWk1nkY.png)


![](/assets/GSVTb0ubPoIglYxCs2Vci2iNndg.png)


1. Token Sampler：带有learnable queries的transformer，该transformer使用交叉注意力机制关注冻结的vision transformer提取的视觉embedding，从而转化成**固定数目**的、可被LLM理解的特征token，同时Token Sampler将视觉特征转化为固定数目的token，此数目通常比vision patch的数目要少，因而可以降低LLM关注图像特征时的计算量。
2. BLIP3的Any-Resolution技术将一幅大的图像裁剪为多个小图像，再依次送入vision transformer和token sampler里处理。为了在裁剪的同时保留全局信息，最后会送入一张缩小版的全图，裁剪后的小图像+缩小的全图的特征最终全部送入LLM。
3. BLIP-3引入了DPO进一步对齐人类指令。由此，模型的训练流程变为Pre-training+SFT+DPO。

**[#MARK#]**：Token Sampler这种方式也可验证是否能让视觉模态更加聚焦在任务被控主体（机械臂/目标物品）上。
