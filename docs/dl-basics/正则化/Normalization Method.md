---
title: "Normalization Method"
order: 1
updated: 2025-08-06
---

使用 Normalization（归一化） 的主要目的，是在深度神经网络训练过程中 稳定和加速训练，同时在一定程度上 提升模型的泛化能力。
1. <strong>加速训练：</strong>在深度网络中，前面层的参数更新会导致后面层的输入分布不断变化，输入分布的变化会让后续层难以稳定学习，需要不断适应新的分布，导致训练变慢。通过归一化操作，将每一层的输入（或激活值）强制保持在一个稳定的分布范围内，归一化后，损失函数的优化曲面变得更“平滑”，梯度方向更稳定，使得可以**使用更大的学习率而不会发散并减少对参数初始化的敏感性。**
2. <strong>正则化：</strong>对于Batch Norm，在训练时，每个 batch 的均值和方差是基于当前 batch 计算的，带有一定的噪声。这种噪声类似于 Dropout 或数据增强，能防止模型对特定样本过度依赖。而对于Layer Norm，归一化于batch无关，没有这个特性。
3. <strong>缓解梯度爆炸：</strong>深度网络中，激活值如果过大或过小（如接近 0 或饱和区），会导致梯度消失或爆炸。归一化将激活值控制在合理范围内（如接近标准正态分布），让激活函数（如 Sigmoid、ReLU）工作在“敏感区”。有助于梯度更有效地反向传播。


### Batch &Layer Norm

![](/assets/dl-basics/正则化/Normalization Method/01.png)

Normalization Method. Each subplot shows a feature map tensor. with $N$ as the batch axis, $C$ as the channel axis, and $(H,W)$ as the spatial axes. The pixels in blue are normalized by the same mean and variance, computed by aggregating the values of these pixels.


$$y=\frac{x-\mathrm{E}[x]}{\sqrt{\mathrm{Var}[x]+\epsilon}}*\gamma+\beta$$


1. **BatchNorm**，是在每个 batch 内，对每个特征通道（channel）在 空间维度（H×W）上 进行归一化。对于图像来说同一通道的统计量（均值、方差）具有稳定性，因此BatchNorm适用于CV，视觉的特征是客观存在的特征。**(不同图像同一通道特征没有相关性，客观存在，归一化导致的数据间距离的变化不影响)**
2. **LayerNorm**，是在单个样本内部，对该样本所有神经元的输出进行归一化，适用于NLP，语义特征更多是由上下文语义决定的一种统计特征[1](https://blog.csdn.net/Little_White_9/article/details/123345062)。**(不同词语语义有相关性，归一化导致的词与词间距离的变化影响表述)**

   - NLP句子长度可变，batch 内样本长度不一：如果使用 BatchNorm，不同长度的序列会导致统计量不稳定，且 padding 会干扰均值方差计算。LayerNorm 对每个样本独立归一化，它不依赖 batch 维度，只关注当前样本的所有特征，因此更适合处理变长序列和上下文敏感的任务。
   - 语义高度依赖上下文：同一个词在不同句子中含义可能完全不同（如“苹果”是水果还是公司？）。因此，特征的分布不是“客观存在”的，而是由整个句子的上下文共同决定的。
   
     1. **LayerNorm 位置选择：Post-LN 与 Pre-LN 对比：**
     
        
        
        ![](/assets/dl-basics/正则化/Normalization Method/02.png)
        
        
        ![](/assets/dl-basics/正则化/Normalization Method/03.png)
        
        
     
        - Post-LN（后归一化）：在Post-LN中，归一化操作是在每个层的计算之后进行的。具体而言，输入首先通过一个层，然后进行归一化操作，最后再传递到下一个层。这种方式可以**保持层之间的信息流动，并且在训练过程中可以更好地控制梯度的传播。**
        - Pre-LN（前归一化）：与Post-LN相反，Pre-LN中的归一化操作是在每个层的计算之前进行的。在Pre-LN中，输入首先进行归一化操作，然后再传递到下一个层进行计算。**这种方式可以减少层之间的耦合，并且在训练过程中可以更好地控制梯度的传播。**
        - Sandwich-LN（夹心归一化）：Sandwich-LN是一种结合了Post-LN和Pre-LN的归一化方式。在这种方法中，输入首先通过一个层，然后进行归一化操作，再传递到下一个层。然后，在下一个层的计算之前，再进行一次归一化操作。**这种方式可以在一定程度上平衡Post-LN和Pre-LN的优势，同时保持层之间的信息流动。**
     
        - Post-LN用于原始Transformer、BERT和GPT-I中，由于输出层附近梯度过大而不稳定，在现有的大型语言模型中很少使用。
        - Pre-LN用于GPT-2及后续的大型语言模型中，训练中更稳定，Pre-LN在底层的梯度往往大于顶层，导致其性能比Post-LN差。

#### Code

```Python
import torch

class BatchNorm:
    def __init__(self, num_features, eps=1e-5, momentum=0.1):
        self.num_features = num_features
        self.eps = eps
        self.momentum = momentum

        # 可学习参数
        self.gamma = torch.ones(num_features)
        self.beta = torch.zeros(num_features)

        # 运行时的均值和方差
        self.running_mean = torch.zeros(num_features)
        self.running_var = torch.ones(num_features)

    def forward(self, x, training=True):
        if x.dim() != 4:
            raise ValueError("输入数据必须是4D张量：[batch_size, channels, height, width]")

        batch_size, channels, height, width = x.shape

        if training:
            # 计算均值和方差
            mean = x.mean(dim=(0, 2, 3), keepdim=True)  # [1, channels, 1, 1]
            var = x.var(dim=(0, 2, 3), keepdim=True)    # [1, channels, 1, 1]

            # 更新运行时的均值和方差
            self.running_mean = (1 - self.momentum) * self.running_mean + self.momentum * mean.squeeze()
            self.running_var = (1 - self.momentum) * self.running_var + self.momentum * var.squeeze()
        else:
            mean = self.running_mean.view(1, channels, 1, 1)
            var = self.running_var.view(1, channels, 1, 1)

        # 归一化
        x_hat = (x - mean) / torch.sqrt(var + self.eps)

        # 缩放和平移
        y = self.gamma.view(1, channels, 1, 1) * x_hat + self.beta.view(1, channels, 1, 1)

        return y

      

# features: (bsz, max_len, hidden_dim)# 
class LayerNorm(nn.Module):
    def __init__(self, features, eps=1e-6):
        super(LayerNorm, self).__init__()
        self.gamma = nn.Parameter(torch.ones(features))
        self.beta = nn.Parameter(torch.zeros(features))
        self.eps = eps
        
    def forward(self, x):
        # 就是在统计每个样本所有维度的值，求均值和方差，所以就是在hidden dim上操作
        # 相当于变成[bsz*max_len, hidden_dim], 然后再转回来, 保持是三维
        mean = x.mean(-1, keepdim=True) 
        # mean: [bsz, max_len, 1]
        std = x.std(-1, keepdim=True) 
        # std: [bsz, max_len, 1]
        # 注意这里也在最后一个维度发生了广播
        return self.gamma * (x - mean) / (std + self.eps) + self.beta
```

### RMSNorm (pre norm)

LayerNorm保证了中心不变性（re-centering invariance）与缩放不变性（re-scaling invariance）,但是LayerNorm每次需要计算均值和方差。RMSNorm的思想就是移除LayerNorm中均值的计算部分：


$$\bar{x}_i = \frac{x_i}{\text{RMS}(x)+\epsilon} \odot g_i \quad \text{RMS}(x) = \sqrt{\frac{1}{H} \sum_{i=1}^{H} x_i^2}$$


$g_i$为可学习的缩放权重, $\odot$表示逐元素相乘。

```Python
import torch
import torch.nn as nn
from torch import Tensor

class RMSNorm(nn.Module):
  def __init__(self, hidden_size: int, eps: float = 1e-6) -> None:
    super().__init__()
    self.eps = eps
    self.weight = nn.Parameter(torch.ones(hidden_size))
  
  def _norm(self, hidden_states: Tensor) -> Tensor:
    variance = hidden_states.pow(2).mean(-1, keepdim=True)
    return hidden_states * torch.rsqrt(variance + self.eps) # torch.rsqrt()比1/torch.sqrt()高效
  
  def forward(self, hidden_states: Tensor) -> Tensor:
    return self.weight * self._norm(hidden_states.float()).type_as(hidden_states)
```

1. 使用RMSNorm的原因：

   1. 计算效率高，比LayerNorm快20%，大模型上效果显著。
   2. 训练稳定性提示，去均值中心化后，训练更加稳定，缓解了Transformer梯度爆炸问题，FP16混合精度训练更加稳定
2. RMSNorm适用于长序列处理（代码生成）、低精度训练（PF16/混合精度）以及资源受限的端侧部署
3. 学习率可比LayerNorm调高10-20%

### DeepNorm

与Post-LN相比，DeepNorm在执行层归一化之前**Up-Scale了残差连接**。


$$x_{l+1} = LN(\alpha x+ G_l(x_l, \theta_l))$$


其中，$\alpha$是一个常数， $G_l(x_l, \theta_l))$是参数为$\theta_l$的第$l$个Transformer子层（即注意力或前馈网络）的函数。

- <strong>残差连接的缩放因子 (</strong>$α$)：在将当前层的输入加到模块输出之前，先用一个常数$α$对其进行缩放。
- <strong>权重矩阵的缩放因子 (</strong>$β$)：在初始化时，对自注意力模块和前馈网络的权重矩阵进行缩放，通常用一个常数$β$

![](/assets/dl-basics/正则化/Normalization Method/04.png)

![](/assets/dl-basics/正则化/Normalization Method/05.png)
