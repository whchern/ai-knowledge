---
title: "DDPM"
order: 0
updated: 2025-12-17
---

## 去噪扩散概率模型（Denoising Diffusion Probabilistic Models，[DDPM](https://arxiv.org/pdf/2006.11239)）

**两个层面上理解下DDPM的过程，分别是基于vae(Variational Auto-Encoder)和基于傅立叶变换。**

1. vae 把图像可学习的方式压缩到一个latent space
2. diffusion 把图像通过n step 压缩成噪声，噪声再通过n step 去噪成图像

![](/assets/aigc/Diffusion Model/DDPM/01.jpg)

### **数据加噪**

$x_t = \alpha_tx_{t-1}+\beta_t\varepsilon_t$, $\varepsilon_t \sim \mathcal{N}(0,I)$

其中$\alpha_t, \beta_t > 0$，且$\alpha_t^2+\beta_t^2=1$，$\beta_t$通常接近于0。


$$\begin{aligned}\bm{x}_t &= \alpha_t \bm{x}_{t-1} + \beta_t \bm{\varepsilon}_t \\&= \alpha_t \big( \alpha_{t-1} \bm{x}_{t-2} + \beta_{t-1} \bm{\varepsilon}_{t-1} \big) + \beta_t \bm{\varepsilon}_t \\&= \cdots \\&= (\alpha_t \cdots \alpha_1) \bm{x}_0 + \underbrace{(\alpha_t \cdots \alpha_2) \beta_1 \bm{\varepsilon}_1 + (\alpha_t \cdots \alpha_3) \beta_2 \bm{\varepsilon}_2 + \cdots + \alpha_t \beta_{t-1} \bm{\varepsilon}_{t-1} + \beta_t \bm{\varepsilon}_t}_{\text{多个相互独立的正态噪声之和}}\end{aligned}$$


花括号内可被视为多个正太噪声之和，和后的分布均值为0， 方差为$(\alpha_t \cdots \alpha_2)^2 \beta_1^2 + (\alpha_t \cdots \alpha_3)^2 \beta_2^2 + \cdots + \alpha_t^2 \beta_{t-1}^2 + \beta_t^2$，在$\alpha_t^2+\beta_t^2=1$恒成立时候，有：


$$(\alpha_t \cdots \alpha_1)^2 + (\alpha_t \cdots \alpha_2)^2 \beta_1^2 + (\alpha_t \cdots \alpha_3)^2 \beta_2^2 + \cdots + \alpha_t^2 \beta_{t-1}^2 + \beta_t^2 = 1$$


则实际上相当于：


$$\begin{aligned}x_t &= \alpha_t x_{t-1} + \sqrt{1 - \alpha_t^2} \varepsilon_t \quad \text{where} \quad \varepsilon_i \sim \mathcal{N}(0, \bm{I}); \\&= \alpha_t \left( \alpha_{t-1} x_{t-1} + \sqrt{1 - \alpha_{t-1}^2} \varepsilon_{t-2} \right) + \sqrt{1 - \alpha_t^2} \varepsilon_t \\&= \alpha_t \alpha_{t-1} x_{t-2} + \left( \sqrt{\alpha_t^2 (1 - \alpha_{t-1}^2)} \varepsilon_{t-1} + \sqrt{1 - \alpha_t^2} \varepsilon_t \right) \\&= \alpha_t \alpha_{t-1} x_{t-2} + \sqrt{1 - \alpha_t^2 \alpha_{t-1}^2} \bar{\varepsilon}_2 \quad \text{where} \quad \bar{\varepsilon}_2 \sim \mathcal{N}(0, \bm{I}); \\&= \cdots \\&= \underbrace{(\alpha_t \cdots \alpha_1)}_{\text{记为 } \bar{\alpha}_t} \bm{x}_0 + \underbrace{\sqrt{1 - (\alpha_t \cdots \alpha_1)^2}}_{\text{记为 } \bar{\beta}_t} \bar{\bm{\varepsilon}}_t, \quad \bar{\bm{\varepsilon}}_t \sim \mathcal{N}(\bm{0}, \bm{I})\end{aligned}$$


并且令$\bar \alpha _T = \prod^T_{i=1}\alpha_i  \approx 0$，使得在经过$T$步后，剩下的几乎为噪声。

### 数据去噪

从数据中学习$x_t \rightarrow x_{t-1}$的模型(主流使用U-Net+Attention结构)，设为$\mu(x_t)$，最直接方式是通过最小化欧式距离进行约束：


$$||x_{t-1}-\mu(x_t)||^2$$


由数据加噪公式可得$x_{t-1} = \frac{1}{\alpha_t}(x_t-\beta_t \varepsilon_t)$，则可以对噪声进行建模：


$$\mu(x_t) = \frac{1}{\alpha_t}(x_t-\beta_t \epsilon_{\theta}(x_t, t))$$


约束函数为：


$$||x_{t-1}-\mu(x_t)||^2=\frac{\beta_t^2}{\alpha_t^2}||\varepsilon_{t}-\epsilon_{\theta}(x_t, t)||^2$$


因而最终加噪为：


$$\begin{aligned}\bm{x}_t &= \alpha_t \bm{x}_{t-1} + \beta_t \bm{\varepsilon}_t \\&= \alpha_t \left( \bar{\alpha}_{t-1} \bm{x}_0 + \bar{\beta}_{t-1} \bar{\bm{\varepsilon}}_{t-1} \right) + \beta_t \bm{\varepsilon}_t \\&= \bar{\alpha}_t \bm{x}_0 + \alpha_t \bar{\beta}_{t-1} \bar{\bm{\varepsilon}}_{t-1} + \beta_t \bm{\varepsilon}_t\end{aligned}$$


得到损失函数的形式为


$$\| \bm{\varepsilon}_t - \bm{\epsilon}_\theta(\bar{\alpha}_t \bm{x}_0 + \alpha_t \bar{\beta}_{t-1} \bar{\bm{\varepsilon}}_{t-1} + \beta_t \bm{\varepsilon}_t, t) \|^2$$


退一步来给出 $\bm{x}_t$原因：事先采样了 $\bm{\varepsilon}_t$，而 $\bm{\varepsilon}_t$ 跟 $\bar{\bm{\varepsilon}}_t$ 不是相互独立的，所以给定 $\bm{\varepsilon}_t$ 的情况下，不能完全独立地采样 $\bar{\bm{\varepsilon}}_t$。

![](/assets/aigc/Diffusion Model/DDPM/02.png)

---

\>>>[变分角度推导](https://zhuanlan.zhihu.com/p/563661713)


**扩散过程被描述为：**

$$q(x_{1:T}|x_{0})=\prod_{t=1}^Tq(x_t|x_{t-1})$$


$$q(x_t|x_{t-1}) = \mathcal{N}(x_t; \sqrt{1-\beta_t}x_{t-1}, \beta_t I)$$


通过**重参数技巧**递归后可以导出$x_0$与$x_t$的分布关系：
$x_t = \sqrt{\bar \alpha_t}x_0 + \sqrt{1-\bar \alpha_t}\epsilon$ ==>查看右图


![](/assets/aigc/Diffusion Model/DDPM/03.png)


**反向过程：**


$$\begin{aligned}p_\theta(\mathbf{x}_{0:T}) &= p(\mathbf{x}_T) \prod_{t=1}^T p_\theta(\mathbf{x}_{t-1} | \mathbf{x}_t) \\p_\theta(\mathbf{x}_{t-1} | \mathbf{x}_t) &= \mathcal{N}(\mathbf{x}_{t-1}; \boldsymbol{\mu}_\theta(\mathbf{x}_t, t), \boldsymbol{\Sigma}_\theta(\mathbf{x}_t, t))\end{aligned}$$


它们的均值和方差由训练的网络$\boldsymbol{\mu}_\theta(\mathbf{x}_t, t)$和$\boldsymbol{\Sigma}_\theta(\mathbf{x}_t, t)$给出。实际上，扩散模型就是要得到这些训练好的网络，因为它们构成了最终的生成模型(**通过重要参数技巧进行采样迭代**)。DDPM对$p_\theta(\mathbf{x}_{t-1} | \mathbf{x}_t)$做了进一步的简化，采样固定方差$\boldsymbol{\Sigma}_\theta(\mathbf{x}_t, t)=\sigma_t^2I$，这里的$\sigma_t^2$可以设定为$\beta_t^2$或者$\tilde{\beta}_t$。

**损失函数：**

分布$q(x_{t-1}|x_t)$无法被直接处理（$x_t$与$x_0$有关，不明确由哪个$x_0$加噪而来），但是加上条件$x_0$的后验分布$q(x_{t-1}|x_t, x_0)$是可以处理的：


$$q(\mathbf{x}_{t-1} | \mathbf{x}_t, \mathbf{x}_0) = \mathcal{N}(\mathbf{x}_{t-1}; \tilde{\boldsymbol{\mu}}(\mathbf{x}_t, \mathbf{x}_0), \tilde{\beta}_t \mathbf{I}) \\q(\mathbf{x}_{t-1} | \mathbf{x}_t, \mathbf{x}_0) = q(\mathbf{x}_t | \mathbf{x}_{t-1}, \mathbf{x}_0) \frac{q(\mathbf{x}_{t-1} | \mathbf{x}_0)}{q(\mathbf{x}_t | \mathbf{x}_0)}$$


$q(\mathbf{x}_{t-1} | \mathbf{x}_t, \mathbf{x}_0)$的均值方差为：


$$\begin{aligned}\tilde{\beta}_t &= \frac{1 - \bar{\alpha}_{t-1}}{1 - \bar{\alpha}_t} \cdot \beta_t \\\tilde{\boldsymbol{\mu}}_t(\mathbf{x}_t, \mathbf{x}_0) &= \frac{\sqrt{\alpha_t} (1 - \bar{\alpha}_{t-1})}{1 - \bar{\alpha}_t} \mathbf{x}_t + \frac{\sqrt{\bar{\alpha}_{t-1}} \beta_t}{1 - \bar{\alpha}_t} \mathbf{x}_0\end{aligned}$$


优化目标为最大化重构$x_0$的概率（通过变分推断得到VLB/ELBO）：


$$\begin{aligned}\log p_\theta(\mathbf{x}_0) &= \log \int p_\theta(\mathbf{x}_{0:T}) d\mathbf{x}_{1:T} \\&= \log \int \frac{p_\theta(\mathbf{x}_{0:T}) q(\mathbf{x}_{1:T} | \mathbf{x}_0)}{q(\mathbf{x}_{1:T} | \mathbf{x}_0)} d\mathbf{x}_{1:T} \\&\geq \mathbb{E}_{q(\mathbf{x}_{1:T} | \mathbf{x}_0)} \left[ \log \frac{p_\theta(\mathbf{x}_{0:T})}{q(\mathbf{x}_{1:T} | \mathbf{x}_0)} \right]\end{aligned}$$


则损失函数为：


$$\begin{aligned}L &= -L_{\text{VLB}} = \mathbb{E}_{q(\mathbf{x}_{1:T} | \mathbf{x}_0)} \left[ -\log \frac{p_\theta(\mathbf{x}_{0:T})}{q(\mathbf{x}_{1:T} | \mathbf{x}_0)} \right] = \mathbb{E}_{q(\mathbf{x}_{1:T} | \mathbf{x}_0)} \left[ \log \frac{q(\mathbf{x}_{1:T} | \mathbf{x}_0)}{p_\theta(\mathbf{x}_{0:T})} \right]\\&=\mathbb{E}_q \left[ \underbrace{D_{\text{KL}}(q(\mathbf{x}_T | \mathbf{x}_0) \| p(\mathbf{x}_T))}_{L_T} + \sum_{t > 1} \underbrace{D_{\text{KL}}(q(\mathbf{x}_{t-1} | \mathbf{x}_t, \mathbf{x}_0) \| p_\theta(\mathbf{x}_{t-1} | \mathbf{x}_t))}_{L_{t-1}} - \underbrace{\log p_\theta(\mathbf{x}_0 | \mathbf{x}_1)}_{L_0} \right]\end{aligned}$$


- $L_T$被当成常数忽视

$$\begin{aligned}L_{t-1} = D_{\text{KL}}(q(\mathbf{x}_{t-1} | \mathbf{x}_t, \mathbf{x}_0) \| p_\theta(\mathbf{x}_{t-1} | \mathbf{x}_t)) \end{aligned}$$

- 


$$\begin{aligned}&= D_{\text{KL}}(\mathcal{N}(\mathbf{x}_{t-1}; \tilde{\boldsymbol{\mu}}(\mathbf{x}_t, \mathbf{x}_0), \sigma_t^2 \mathbf{I}) \| \mathcal{N}(\mathbf{x}_{t-1}; \boldsymbol{\mu}_\theta(\mathbf{x}_t, t), \sigma_t^2 \mathbf{I})) \\&= \frac{1}{2} \left( n + \frac{1}{\sigma_t^2} \|\tilde{\boldsymbol{\mu}}_t(\mathbf{x}_t, \mathbf{x}_0) - \boldsymbol{\mu}_\theta(\mathbf{x}_t, t)\|^2 - n + \log 1 \right) \\&= \frac{1}{2\sigma_t^2} \|\tilde{\boldsymbol{\mu}}_t(\mathbf{x}_t, \mathbf{x}_0) - \boldsymbol{\mu}_\theta(\mathbf{x}_t, t)\|^2 + C \\& = \mathbb{E}_{\mathbf{x}_0, \boldsymbol{\epsilon} \sim \mathcal{N}(0, \mathbf{I})} \left[ \frac{\beta_t^2}{2 \sigma_t^2 \alpha_t (1 - \bar{\alpha}_t)} \|\boldsymbol{\epsilon} - \boldsymbol{\epsilon}_\theta(\sqrt{\bar{\alpha}_t} \mathbf{x}_0 + \sqrt{1 - \bar{\alpha}_t} \boldsymbol{\epsilon}, t)\|^2 \right]\end{aligned}$$


- $L_0$:

  ![](/assets/aigc/Diffusion Model/DDPM/04.png)

简化后损失函数为：


$$\mathbb{E}_{\mathbf{x}_0, \boldsymbol{\epsilon} \sim \mathcal{N}(0, \mathbf{I})} \left[ \|\boldsymbol{\epsilon} - \boldsymbol{\epsilon}_\theta(\sqrt{\bar{\alpha}_t} \mathbf{x}_0 + \sqrt{1 - \bar{\alpha}_t} \boldsymbol{\epsilon}, t)\|^2 \right]$$


### 降低方差


### 推理

训练完之后，从一个随机噪声 $\bm{x}_T \sim \mathcal{N}(\bm{0}, \bm{I})$ 出发执行式$T$步$\mu(x_t) = \frac{1}{\alpha_t}(x_t-\beta_t \epsilon_{\theta}(x_t, t))$来进行生成：


$$\bm{x}_{t-1} = \frac{1}{\alpha_t} \left( \bm{x}_t - \beta_t \epsilon_\theta(\bm{x}_t, t) \right)$$


这对应于自回归解码中的**Greedy Search**。如果要进行Random Sample，那么需要补上噪声项：


$$\bm{x}_{t-1} = \frac{1}{\alpha_t} \left( \bm{x}_t - \beta_t \epsilon_\theta(\bm{x}_t, t) \right) + \sigma_t \bm{z}, \quad \bm{z} \sim \mathcal{N}(\bm{0}, \bm{I})$$


一般来说，可以让 $\sigma_t = \beta_t$，即正向和反向的方差保持同步。

### 超参数设置

在DDPM中，$T=1000$，对于$α_t$的选择：


$$\alpha_t = \sqrt{1- \frac{0.02t}{T}}$$


在重构的时候用了欧氏距离作为损失函数，而一般用DDPM做图片生成，欧氏距离并不是图片真实程度的一个好的度量，VAE用欧氏距离来重构时，往往会得到模糊的结果，除非是输入输出的两张图片非常接近，用欧氏距离才能得到比较清晰的结果，所以选择尽可能大的$T$，正是为了使得输入输出尽可能相近，减少欧氏距离带来的模糊问题。

选择单调递减的$α_t$也有类似考虑。当$t$比较小时，$x_t$还比较接近真实图片，所以要缩小$x_{t−1}$与$x_t$的差距，以便更适用欧氏距离，因此要用较大的$α_t$；当$t$比较大时，$x_t$已经比较接近纯噪声了，噪声用欧式距离影响较小，所以可以稍微增大$x_{t−1}$与$x_t$的差距，即可以用较小的$α_t$。

---

## 参考

1. [生成扩散模型漫谈（一）：DDPM = 拆楼 + 建楼](https://kexue.fm/archives/9119)
2. [扩散模型之DDPM](https://zhuanlan.zhihu.com/p/563661713)
3. [深入浅出【Diffusion Model】之DiT—Diffusion Transformer](https://zhuanlan.zhihu.com/p/1945531812815275721)
