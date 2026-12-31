---
title: "分析"
lastUpdated: "2026-02-07"
---

## 泛函


## 变分

变分（Variational）是研究泛函在函数空间中对函数微小扰动的响应，用于寻找使泛函取极值的函数形式的方法。


$$f(x) + \varepsilon\,\eta(x)$$


- 变分研究的是 **函数整体形状的微小变化。变分本质上是“函数空间中的导数”**

其中：

- $\varepsilon$是无穷小标量
- $\eta(x)$ 是**任意扰动函数（variation function）**

变分通常作用在 **泛函（functional）** 上：


$$\mathcal{J}[f] = \int L\bigl(x, f(x), f'(x)\bigr)\, dx ,$$


定义（变分）：


$$\begin{aligned}\delta \mathcal{J}[f]\;=\;\left.\frac{d}{d\varepsilon}\,\mathcal{J}\bigl[f + \varepsilon \eta\bigr]\right|_{\varepsilon = 0}.\end{aligned}$$


如果$\delta \mathcal{J}[f] = 0$，则称$f$是该泛函的**驻点**（通常是极值）

### 机器学习中的变分

在概率轮中，概率分布$q(z)$本质上是一个函数，满足：


$$q(z)≥0,∫q(z)dz=1$$


$q(z)∈\mathcal{F}$是 **函数空间中的元素。**

机器学习中对分布函数的优化，通常面临问题：

模型中存在**潜变量**$z$，而真实后验：$p(z∣x)=\frac{p(x,z)}{p(x)}$

其中 evidence $p(x)=∫p(x,z)dz$通常不可计算。因此引入变分分布，引入一个可控的分布族：


$$q(z)∈\mathcal{Q}$$


目标是：$q^∗(z)=\text{arg}\text{min}_{q∈\mathcal{Q}}\text{KL}(q(z)∥p(z∣x))$

利用KL展开：


$$logp(x)=\mathcal{L}(q)+\text{KL}(q(z)∥p(z∣x))$$


$$\mathcal{L}(q)=\mathbb{E}_{q(z)}[logp(x,z)]−\mathbb{E}_{q(z)}[logq(z)]$$


其中$\mathcal{L}(q)$是一个标准的泛函


$$\mathcal{L}:q(z)↦\mathbb{R}$$


优化目标变成了


$$max_q\mathcal{L}(q)$$


这是一个 **变分优化问题。**
