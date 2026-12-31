---
title: "概率论/数理统计"
lastUpdated: "2026-03-11"
---

## 基础符号

- **大写字母**$X$：随机变量
- **小写字母** $x$：随机变量的一个具体取值
- **大写**$P(\cdot)$：概率测度（概率算子/概率值）
- **小写** $p(\cdot)$：概率密度函数 / 概率质量函数（函数值）


$$p(x)=f_X(x)$$


$$p(x)=P(X=x)$$


$$P(a&lt;X&lt;b)=∫_a^bp(x)dx$$


- 
- https://zhuanlan.zhihu.com/p/612898756

## 频率派 vs 贝叶斯派

已知一组数据集$D=\{x_1, x_2, ..., x_n\}$是独立地从概率分布$P(X)$上采样生成的，且$P(X)$具有确定的形式（如高斯分布，二项分布等）但参数$\theta$未知。

问题：如何根据数据集$D$估计参数 ?

为了解决上述问题，统计学界存在两种不同的解决方案：

- 频率学派：参数$\theta$是一个客观存在的固定值，其可以通过找到使数据集$D$出现可能性最大的值，对参数$\theta$进行估计，此便是极大似然估计的核心思想。
- 贝叶斯学派：参数$\theta$是一个随机变量，服从一个概率分布（$\theta$不是一个客观存在的固定值，而是可以取很多不同值的变量，且具有相应的可能性），其首先根据主观的经验假定的概率分布为$P(\theta)$ （先验分布，往往并不准确），然后根据观察到的新信息（数据集$D$）对其进行修正，此时的概率分布为$P(\theta|D)$ （后验分布）。

### 贝叶斯（Bayes）公式


$$p(\theta|x)=\frac{p(x|\theta)p(\theta)}{p(x)}$$


- 先验（prior）：$p(\theta)$
- 似然（likelihood）：$p(X|\theta)$，在特定$x$下$\theta$的似然
- 后验（posterior）：$p(\theta|X)$
- 后验概率 = (似然性$\times$先验概率)/标准化常量$p(x)=∫p(x∣θ)p(θ)dθ=∫p(x, θ)dθ$用于归一化获取后验概率，通常也被称为证据项（evidence）

## 极大后验估计（MAP）& 极大似然估计（MLE）

### MLE, Maximum Likelihood Estimation

找到使数据集$D$出现可能性最大的值，对参数$\theta$进行估计，即


$$\hat \theta = \text{argmax}_{\theta} p(x|\theta)$$


### MAP, Maximum A Posteriori Estimation

取分布最高点的对应参数值（通常被称为后验众数），就称为极大后验估计，MAP是要取$\hat  \theta=\text{argmax}_{\theta}p(\theta|x)$，大多数时候后验分布的计算困难，因此


$$\begin{aligned}\hat  \theta&=\text{argmax}_{\theta}p(\theta|x)\\&=\text{argmax}_{\theta}\frac{p(\theta|x)p(\theta)}{p(x)}\\&=\text{argmax}_{\theta}{p(\theta|x)p(\theta)}\end{aligned}$$


取log后为


$$\begin{aligned}\hat  \theta=\text{argmax}_{\theta}(logp(\theta|x)-logp(\theta))\end{aligned}$$


## ELBO, Evidence Lower Bound

从边缘似然（evidence）出发：


$$\log p(x) = \log \int p(x,z)\,dz$$


引入变分分布 $q(z)$:


$$\log p(x)=\log \int q(z)\,\frac{p(x,z)}{q(z)}\,dz$$


写成期望：


$$\log p(x)=\log \mathbb{E}_{q(z)}\!\left[\frac{p(x,z)}{q(z)}\right]$$


由Jensen 不等式


$$\log \mathbb{E}_{q(z)}[f(z)]\ge\mathbb{E}_{q(z)}[\log f(z)]$$


则有：


$$\log p(x)\ge\mathbb{E}_{q(z)}\!\left[\log \frac{p(x,z)}{q(z)}\right]$$


将右侧展开有：


$$\mathcal{L}(q)=\mathbb{E}_{q(z)}[\log p(x,z)]-\mathbb{E}_{q(z)}[\log q(z)]$$


可获得证据下界（ELBO, Evidence Lower Bound）

$\log p(x) \ge \mathcal{L}(q) =\mathbb{E}_{q(z)}[\log p(x,z)]-\mathbb{E}_{q(z)}[\log q(z)]$（ELBO)

引入KL定义：


$$\mathrm{KL}\!\left(q(z)\,\|\,p(z\mid x)\right)=\mathbb{E}_{q(z)}\!\left[\log \frac{q(z)}{p(z\mid x)}\right]$$


代入


$$p(z\mid x) = \frac{p(x,z)}{p(x)}$$


得


$$\begin{aligned}\mathrm{KL}\!\left(q(z)\,\|\,p(z\mid x)\right)&=\mathbb{E}_{q(z)}\!\left[\log q(z) - \log p(x,z) + \log p(x)\right]\\&=\mathbb{E}_{q(z)}[\log q(z)]-\mathbb{E}_{q(z)}[\log p(x,z)]+\log p(x)\end{aligned}$$


（$\log p(x)$是常数）

则有


$$\log p(x)=\mathbb{E}_{q(z)}[\log p(x,z)]-\mathbb{E}_{q(z)}[\log q(z)]+\mathrm{KL}\!\left(q(z)\,\|\,p(z\mid x)\right)$$


$$\log p(x)=\mathcal{L}(q)+\mathrm{KL}\!\left(q(z)\,\|\,p(z\mid x)\right)$$


因此**ELBO + KL = log evidence**

机器学习中通常用$q(z)$近似$p(z|x)$，则要求最小化$\mathrm{KL}\!\left(q(z)\,\|\,p(z\mid x)\right)$，


$$\mathrm{KL}\!\left(q(z)\,\|\,p(z\mid x)\right) = \log p(x) - \mathcal{L}(q)$$


因$\log p(x)$是常数，优化目标变成了


$$max_q\mathcal{L}(q)$$


这是一个**变分优化问题。**

> ELBO 主要有以下 4 个关键用途：
> 
> 1. **解决“难以处理的后验推断”问题 (Variational Inference)**
> 
> 在贝叶斯推断中，我们通常想求后验分布$p(z|x)$。根据贝叶斯公式：
> 

$$p(z|x) = \frac{p(x,z)}{p(x)} = \frac{p(x,z)}{\int p(x,z) dz}$$

> 
> 
> 分母 $p(x)$ 通常涉及高维积分，难以直接计算。
> 
> - ELBO 的作用：既然算不出 $p(x)$，就最大化它的下界 $\mathcal{L}(q)$。
> - 原理：由推导可知 $\log p(x) = \mathcal{L}(q) + \text{KL}(q \parallel p)$。
> 
>   - $\log p(x)$ 是固定值（对于给定数据）。
>   - **最大化 $\mathcal{L}(q)$ 等价于 最小化 $\text{KL}(q \parallel p)$。**
> - 结果：通过优化 ELBO，可以找到一个变分分布 $q(z)$，使其尽可能接近真实的后验分布 $p(z|x)$，从而绕过复杂的积分计算。
> 
> 1. **作为生成模型的训练目标 (如 VAE)**
> 
> 在深度学习中，ELBO 是 **变分自编码器 (VAE, Variational Autoencoder)** 的核心损失函数。
> 
> 将联合分布分解为 $p(x,z) = p(x|z)p(z)$，ELBO 可以重写为：
> 

$$\mathcal{L}(q) = \underbrace{\mathbb{E}_{q(z)}[\log p_{\theta}(x|z)]}_{\text{重构误差 (Reconstruction)}} - \underbrace{\text{KL}(q_{\phi}(z) \parallel p(z))}_{\text{正则化项 (Regularization)}}$$

> 
> 
> - 第一项（重构误差）：鼓励解码器 $p_{\theta}(x|z)$ 能够从采样出的 $z$ 还原出原始数据 $x$。这保证了模型能学会数据的特征。
> - 第二项（KL 散度）：鼓励编码器 $q_{\phi}(z)$ 生成的分布接近先验分布 $p(z)$（通常是标准正态分布）。这保证了潜在空间（Latent Space）的连续性和平滑性，使得可以从先验分布采样并生成新数据。
> - 用途：在训练 VAE 时，通过梯度下降最大化这个 ELBO，从而同时训练编码器和解码器。
> 
> 1. **模型选择与评估**
> 
> 由于 $\log p(x) \ge \mathcal{L}(q)$，ELBO 提供了数据对数似然的一个**下界估计**。
> 
> - 用途：在比较不同的概率模型时，如果模型 A 的 ELBO 显著**高于**模型 B，通常意味着模型 **A 对数据的拟合程度更好**（即 $p(x)$ 更大）。
> - 注意：这只是一个下界，不是精确值，但在很多情况下是一个有效的代理指标。
> 
> 1. **平衡拟合能力与模型复杂度**
> 
> 从信息论的角度看，ELBO 的优化过程体现了一种权衡：
> 
> - 拟合数据：通过最大化 $\mathbb{E}[\log p(x,z)]$，模型试图解释观测到的数据。
> - 防止过拟合：通过最大化 $-\mathbb{E}[\log q(z)]$（即最大化 $q(z)$ 的熵），或者通过 KL 项约束 $q(z)$ 不要偏离先验 $p(z)$ 太远。
> - 用途：这种机制使得模型在学习数据特征的同时，保持潜在变量的简洁性，避免模过拟合。
