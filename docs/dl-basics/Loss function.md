---
title: "Loss function"
order: 2
updated: 2026-10-14
---

## Focal loss

参考：>>[click](https://www.bilibili.com/video/BV1yaUxBTEX5?spm_id_from=333.788.videopod.sections&vd_source=4cb5d16c51bc8e4e6aa6a2e79c317041)&lt;&lt;


## Soft BCE：标签平滑 + 正样本加权


**思想：`soft_bce` = 「别让标签太绝对」+「正样本更重要」+「用 BCE 训练二分类 logit」。**


在二分类 / 打分头（如 NLI score head、召回精排打分）里常见这样一段实现：先对标签做平滑，再给正样本加权，最后走 `binary_cross_entropy_with_logits`。可以拆成三步理解：**标签平滑 → 正负样本加权 → BCE**。

### 第一步：标签平滑


$$target=y(1-\epsilon)+(1-y)\epsilon$$


以 $\epsilon=0.1$ 为例：

| 原始标签 $y$ | 平滑后 $target$ |
|-|-|
| 1 | $1\times0.9+0\times0.1=0.9$ |
| 0 | $0\times0.9+1\times0.1=0.1$ |

也就是把 hard label 换成 soft label。

#### 不使用绝对 0 / 1 的原因

若 $target=1$，则 $-[1\cdot\log\sigma(x)]$ 单调递减，**最优 logit 是** $+\infty$——模型会被鼓励无限推高正样本 logit，导致过度自信。

平滑成 $0.9$ 后，令导数为零可得最优解 $\sigma(x^*)=0.9$，即：


$$x^*=\ln\frac{0.9}{0.1}=\ln 9\approx2.197$$


目标从"无穷大"变成了**一个有限值**，这就是标签平滑抑制过度自信的机制。

### 第二步：正样本加权

```Python
w = torch.where(y > 0.5, pos_weight, 1.0)
```

即正样本 $w=pos_weight$，负样本 $w=1$。若 $pos_weight=3$，正样本的 loss 贡献被放大 3 倍，常用于正负样本不平衡或希望提召回的场景。


**注意：判断用的是原始 `y`，不是平滑后的 `target`。**`y` 回答"这个样本是不是正样本"，`target` 只是让训练目标别太绝对——两者职责不同，用 `target` 判断会随 $\epsilon$ 漂移。


### 第三步：BCE with logits


$$L=-[t\cdot\log\sigma(x)+(1-t)\cdot\log(1-\sigma(x))]$$


`binary_cross_entropy_with_logits` 把 sigmoid 与 BCE 合并计算（log-sum-exp trick），比先 `sigmoid` 再 `BCELoss`**数值更稳定**，避免 $\log 0$。

最后 `(w * BCE).mean()` 是逐元素加权后取均值，分母仍为样本数 $N$：


$$loss=\frac{3L_1+L_2+3L_3+L_4}{4}$$


### 一个易踩的坑：与 PyTorch 内置 `pos_weight` 不等价

这是复现论文 / 代码时最容易出错的地方。按官方文档，`BCEWithLogitsLoss(pos_weight=p_c)` 的形式是：


$$l=-w_n\left[p_c\cdot y\cdot\log\sigma(x)+(1-y)\cdot\log(1-\sigma(x))\right]$$


**`pos_weight` 只乘在正类项** $y\log\sigma(x)$ **上<strong>，而手写代码是把</strong>整个正样本 loss** 乘 $pos_weight$。两者并不等价，后果是**最优点会漂移**：

令 $\sigma(x)=p$，对 $p$ 求导置零可得最优点 $p^*=\dfrac{p_c\cdot t}{1-t+p_c\cdot t}$，对应 $\text{logit}^*=\ln\dfrac{p_c\cdot t}{1-t}$。以 $\epsilon=0.1$、$pos_weight=3$ 为例：

|  | 手写（乘整个 loss） | PyTorch 内置 `pos_weight` |
|-|-|-|
| 正样本 $t=0.9$ | $p^*=0.9$，$\text{logit}\approx2.197$ | $p^*\approx0.964$，$\text{logit}\approx3.296$ |
| 负样本 $t=0.1$ | $p^*=0.1$，$\text{logit}\approx-2.197$ | $p^*\approx0.25$，$\text{logit}\approx-1.099$ |

两点结论：

1. **手写版只放大正样本的梯度贡献，不改变最优点**——正样本目标仍是 0.9。
2. **内置 `pos_weight` 会抬高两端的目标概率**，负样本也从 0.1 被抬到 0.25。原因是平滑后两端都含正类项，而它被 $p_c$ 放大了。


<strong>本质：差异只在「有标签平滑」时才显现。</strong>标签严格为 0/1 时，两者都退化成 $-3\log p$（正）与 $-\log(1-p)$（负），完全等价；一旦引入 $\epsilon$，内置 `pos_weight` 会把目标概率整体推高，手写版则不会。


### 实践建议

- $\epsilon$ 常取 $0.05\sim0.1$；过大反而会削弱正负样本的区分度。
- 手写版 `$w$` 的 `dtype` 要与 `BCE` 一致，否则可能触发类型提升或报错。
- 加权后 `.mean()` 的分母仍是 $N$，整体 loss 量级被放大，等效于正样本学习率变大；若想保持量级可比，可改用加权和 / 有效样本数做归一化。
- 处理正负样本不平衡还有另一条路线——**Focal loss**，机制不同：本节的加权是**放大正样本贡献**，Focal 是**按难易程度动态衰减易样本贡献**，两者可按需选用或叠加。

参考：

- [BCEWithLogitsLoss — PyTorch 官方文档](https://docs.pytorch.org/docs/stable/generated/torch.nn.BCEWithLogitsLoss.html)
