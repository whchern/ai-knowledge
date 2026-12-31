---
title: "Uncertainty"
order: 24
updated: 2024-11-20
---

## Randomized Prior Function（RPF）

- **这类方法主要关注如何从后验分布采样。**

### Random Priors

paper:  [CONSERVATIVE UNCERTAINTY ESTIMATION  BY FITTING PRIOR NETWORKS](https://openreview.net/attachment?id=BJlahxHYDS&name=original_pdf)

BLOG: [【深度学习 149】Random Priors](https://zhuanlan.zhihu.com/p/196766657)

<strong>解决的问题：</strong>给定$N$个训练数据$X=\{x_i\}$，$i=1,⋯,N$和相应的标签$y_1,⋯,y_N\in \mathbb{R}^M$，预测给定测试数据点$x*$上的epistemic uncertainty （即数据量不足引起的估计不准确）。

<strong>建模：</strong>数据和先验函数$x\in \mathbb{R}^K$，$f(x)\in \mathbb{R}^M$（在实验中，先验函数是随机初始化的神经网络）；假设有$N$个训练数据，记做$X=\{x_i\}$，$i=1,⋯,N$；相应的标签记做$y_1,⋯,y_N\in \mathbb{R}^M$ ；测试数据记做$x*$。后验函数 $f_{Xy}(x∗)=f(x∗|x_1,⋯,x_N,y_1,⋯,y_N)$ 一般是拿到数据之后，**基于先验做了一定调整/学习之后的函数。**

- Priors: $f:\mathbb{R}^K \rightarrow \mathbb{R}^m$
- Posterior: $f_{Xy}(x∗)=f(x∗|x_1,⋯,x_N,y_1,⋯,y_N)$ 
- The variance of prediction: $\sigma_{Xy}^2(x*)$

**Gaussian Process (GP) :** a GP can be defined by a mean function and a covariance  function. Formally, the notation $\mathcal{GP}(\mu,k)$ refers to a GP with 

- **mean function**: $\mu:\mathbb{R}^K\rightarrow \mathbb{R}$. $\mu(X) = \mathbb{E}[f(X)]$
- a positive-definite kernel function$k :\mathbb{R}^K \times \mathbb{R}^K \rightarrow \mathbb{R}$.  $k(X,X)=\mathbb{E}[(f(X)-\mu(X))(f(X)-\mu(X))^T]$

GPs can be used to model two kinds  of uncertainty: 

**epistemic uncertainty**, which reflects lack of knowledge about unobserved values of $\phi$(the unknown function) and **aleatoric uncertainty**, which reflects measurement noise. 

- GP assumes $f(x)$is Gaussian.
- Data: $y_i = \phi(x_i)+\epsilon_i$, where $\epsilon_i \sim \mathcal{N}(0,\sigma_A^2)$ is the aleatoric noise.
- Priors: $\mathcal{GP}(0,k)$
- Posterior: $\mathcal{GP}(\mu,k)$ 
- For GPs, the mean and  covariance of the posterior GP on $y$ evaluated at $x$ can be expressed as  

![](/assets/MC5QbzglJocf1ExnuHwcDKXxn8f.png)

![](/assets/C7V9bK7QIo1YUrxBEivc1jBXn6f.png)

**the posterior covariance does not depend on $y$. It only depends on the distance between the testing point and the training points and the strength of the prior** $(k)$.

Proof[[CITE](https://blog.csdn.net/weixin_43728138/article/details/108392520)]:


$$f(X)∼N(\mu(X),k(X,X))$$


$$Y=f(X)+\epsilon \sim N(\mu(X),k(X,X)+\sigma_A^2I)$$


![](/assets/PVNTbK5j0odALRxFE7pcgoWCnWg.png)

![](/assets/SYmFbqEQTobyPhxQKHFcSHGOn7R.png)

**Prior：** The process of obtaining the network uncertainties involves randomly initialized prior net works, which are never trained.


![](/assets/RD9Db8RNio2pPExQdCFcdZBench.png)

## Deep Ensemble

- **主要方法是训练多个有监督模型，并且用多个模型输出的差距来衡量不确定度。由于多个模型都在训练，这些模型有可能训练到产生类似的结果，这样其实低估了不确定度。并且这类方法没有和贝叶斯框架联系起来，没有理论支撑。**

## Dropout

- **一方面可以被看做是近似的贝叶斯推断，另外一方面它也可以被看做是一种ensemble方法，只不过ensemble内的各个模型是共享参数的。同时，它也会产生overconfident estimates；**

## Bayesian Neural Networks

- **专门对于神经网络权重的分布去建模**
