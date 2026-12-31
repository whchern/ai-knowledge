---
title: "CLIP"
order: 2
updated: 2025-08-07
---

## [CLIP](https://arxiv.org/pdf/2103.00020)

![](/assets/IrIFbfgOKoG3LVxjh3nckyQpnlf.png)

CLIP（Contrastive Language-Image Pretraining）中的 **交叉熵损失** 是一种 **对比学习（Contrastive Learning）损失**，用于最大化**图文对（image-text pairs）的一致性**，并最小化不匹配对之间的相似度。

CLIP 的损失函数本质上是 **对比交叉熵损失（Contrastive Cross-Entropy Loss）**，在 **图像与文本之间做对比匹配**。

---

1. **输入与表示**

假设一个 batch 中有 $N$ 个图文对（image-text pairs），记为：

- 图像嵌入：${v_1, v_2, \dots, v_N} \in \mathbb{R}^d$
- 文本嵌入：${t_1, t_2, \dots, t_N} \in \mathbb{R}^d$

经过 CLIP 模型中的图像编码器和文本编码器后，都会被 **单位化（L2-normalize）**：


$$\hat{v}_i = \frac{v_i}{\|v_i\|}, \quad \hat{t}_i = \frac{t_i}{\|t_i\|}$$


---

1. **相似度计算（cosine similarity）**

CLIP 使用 **点积等价于 cosine 相似度**（因为已经归一化）：


$$s_{ij} = \text{sim}(v_i, t_j) = \hat{v}_i^\top \hat{t}_j$$


通常还乘以一个 **可学习的温度参数**$\tau$来控制分布的“平滑度”：


$$\text{logits}_{ij} = \frac{\hat{v}_i^\top \hat{t}_j}{\tau}$$


构建一个 $N \times N$ **的相似度矩阵**，图像对所有文本的相似度，文本对所有图像的相似度都可通过这个矩阵获取。

---

1. **交叉熵损失计算**

CLIP 中使用 **双向的交叉熵损失**：

1. 图像->文本（Image-to-Text）损失：

对于每一幅图像 $v_i$，正样本是对应的文本 $t_i$，负样本是其余所有 $t_j$：


$$\mathcal{L}_{\text{I2T}} = \frac{1}{N} \sum_{i=1}^{N} -\log \frac{\exp(\hat{v}_i^\top \hat{t}_i / \tau)}{\sum_{j=1}^{N} \exp(\hat{v}_i^\top \hat{t}_j / \tau)}$$


1. 文本->图像（Text-to-Image）损失：

同理，对于每一段文本$t_i$，正样本是对应的图像$v_i$：


$$\mathcal{L}_{\text{T2I}} = \frac{1}{N} \sum_{i=1}^{N} -\log \frac{\exp(\hat{t}_i^\top \hat{v}_i / \tau)}{\sum_{j=1}^{N} \exp(\hat{t}_i^\top \hat{v}_j / \tau)}$$


最终损失：


$$\mathcal{L}_{\text{CLIP}} = \frac{1}{2} \left( \mathcal{L}_{\text{I2T}} + \mathcal{L}_{\text{T2I}} \right)$$


---

1. **代码（PyTorch-like）**

```Python
# 假设 v, t: [N, D] 是归一化后的图像和文本特征
logits = v @ t.T / temperature   # [N, N]

labels = torch.arange(N).to(device)

loss_i2t = F.cross_entropy(logits, labels)
loss_t2i = F.cross_entropy(logits.T, labels)

loss = (loss_i2t + loss_t2i) / 2
```

## [SLIP](https://arxiv.org/pdf/2112.12750v1)

<strong>[#MARK#]：</strong>对齐训练通常只在分类任务上进行，对于VLA，是否可以post training SLIP或者CLIP模型，对齐low level指令（Action）与图像的距离

SLIP是一种结合语言监督和图像自监督的框架，以学习没有类别标签的视觉表征。


![](/assets/RtVHb6jXVoMZXxx2AV5cwsPtnYg.png)


![](/assets/AMOzbwmHFoQKCJxzvCNc0AOLnth.png)


###  SLIP-SimCLR

通过拉近增强后的同一图像的表示，拉远不同图像的表示，来学习一个有判别性的图像编码器，无需任何标签。

![](/assets/ZLh6b7Igvok14oxxT1WcR8qJn1c.png)

```Python
li = CrossEntropy(logit, label)     # 图像到文本（I2T）
lt = CrossEntropy(logit.T, label)   # 文本到图像（T2I）
loss = (li + lt) / 2

logit = z1 @ z2.T               # [N, N]，z1对z2的相似度
logit1 = z1 @ z1.T - mask       # [N, N]，z1对z1相似度，屏蔽自身
logit2 = z2 @ z2.T - mask       # [N, N]，z2对z2相似度，屏蔽自身
```
