---
title: "Flow matching"
order: 2
updated: 2026-04-23
---

## Normalization Flow

### Preliminary

让$X$服从均匀分布$U(0,1)$, 让变量$Y=2X+1$，即$Y$是$X$的**双射**仿射变换，如图所示：

![](/assets/embodied-ai/模仿学习/Flow matching/01.png)

绿色正方形和蓝色长方形分别表示两个分布$p(x)$和$p(y)$的概率分布，由于任何一个概率分布的积分均为1，所以他们的面积都是1。也就是说，当$X$水平被拉长两倍后，竖直方向上也会相应的被压缩成原来的一半。

- 微分的角度来分析：给$x$一个变化量$dx$之后， $y$的变化量记为$dy$。由于要保证二者的变化量相等，则有（**由于$x$和$y$满足双射，则任意$dx$体积内包含的概率与其映射到的$dy$内包含的概率是相等的，且概率密度处处大于0，据此可以根据变量替换定理推导**）：


$$p(x)dx=p(y)dy$$


进一步地，转换后的概率分布$p(y)=p(x)|\frac{dx}{dy}|$，取对数之后得到：


$$\ln p(y)=\ln p(x)+ \ln |\frac{dx}{dy}|$$


![](/assets/embodied-ai/模仿学习/Flow matching/02.png)

- 考虑多变量的情况：


$$\begin{bmatrix}x'\\y'\end{bmatrix}  =A\begin{bmatrix}x\\y\end{bmatrix}  =\begin{bmatrix} a, b\\c, d\end{bmatrix}\begin{bmatrix}x\\y\end{bmatrix}$$

  - **线性变换**。对于两个变量的情况，给定一个边长为1的小方块，给它乘以矩阵$A$其变成了一个平行四边形，如图所示。此时，平行四边形的大小变为$ad-bc$，正是矩阵$A$的行列式(**一个矩阵的行列式的值表示的是该矩阵对空间所做的变换，将原来的空间放大或缩小了多少倍**)。在高维情况时依旧成立，即线性变换之后的体积等于转换矩阵的行列式。
  - **非线性变换**。当变换是非线性时，每个点对应的体积变化是$|\det(J(f^{-1}(y)))|$，这里 $J(f^{-1}(y))$ 代表变换函数逆函数的雅可比矩阵，也就是 $\left| \frac{dx}{dy} \right|$ 的高维形式。

>  $J_f$ 与 $J_{f^{-1}}$ 互为逆矩阵。事实上，互为逆变换的$f$与$f^{-1}$，其二者对应的雅可比矩阵互为逆阵。因此，由行列式的性质可得它们的雅可比行列式互为倒数，即  
> 

$$|\det J_f| = |\det J_{f^{-1}}|^{-1}$$

> 

**总结**

假设有一变量$x$，服从分布$x \sim p_x(x)$，有一变换$f$，$y = f(x)$，$p_x(x)$是已知的一种简单分布，变换$f$可逆，且$f$与$f^{-1}$都可微分。现在要求$p_y(y)$，即随机变量$y$的概率密度函数。因为概率之和相等：


$$\int_{x} p_x(x) \, dx = 1 = \int_y p_y(y) \, dy$$


$$\begin{align}    &y = f(x),\\    &|p_y(y)dy| = |p_x(x)dx|,\\    &p_y(y) = p_x(x)|\frac{dx}{dy}|,\\    &p_y(y) = p_x(f^{-1}(y)) \cdot |\det\left(J_{f^{-1}}(y)\right)|,\\    &p_y(y) = p_x(x) \cdot |\det\left(J_{f}(x)\right)|^{-1},\\    &\ln p_y(y) = \ln p_x(f^{-1}(y)) + \ln |\det(J_{f^{-1}}(y))|\\    &\ln p_y(y) = \ln p_x(x) - \ln |\det(J_f(x))|.\end{align}$$


也就是说，行列式可以被认为是变换 $y = f(x)$ 的局部线性体积变化率。

### Definition of Normalization Flow

给定一个可逆映射$f: \mathbb{R}^d \rightarrow \mathbb{R}^d$ ，用它将随机变量$\boldsymbol x\sim p_{\boldsymbol x}(\boldsymbol x)$变换为新的变量$\boldsymbol y=f(\boldsymbol x)$后，新变量的分布为：


$$p_{\boldsymbol y}(\boldsymbol y) = p_{\boldsymbol x}(\boldsymbol x) \cdot |\det\left(J_{f}(\boldsymbol x)\right)|^{-1}$$


为了构建足够复杂的分布，我们可以用多个类似的可逆映射，映射套映射：


$$\begin{align}  &\boldsymbol y_{k} = f_k \circ f_{k-1} \circ \dots \circ f_1(\boldsymbol x),\\  &\det J_{f_{i}\circ f{j}}(\boldsymbol x) = \det J_{f_{i}}(\boldsymbol x)\cdot \det J_{f_{j}}(\boldsymbol x)\end{align}$$


此时变量分布为：


$$\ln p_{\boldsymbol y}(\boldsymbol y) = \ln p_{\boldsymbol x}(\boldsymbol x) - \sum_{i=1}^k \ln |\det(J_{f_i}(\boldsymbol x))|$$


1. **Properties of Normalizing Flow**

   1. $\boldsymbol y$与$\boldsymbol x$必须维度相同，因为只有维度相同，下面的变换$f$才可能可逆；
   2. 变换$f$必须可逆，且$f$和$f$的逆必须可导；
   3. 变换$f$可以由多个符合条件 b 的变换$f_i$组合而成。
2. **Application of Normalizing Flow**

   1. Sampling：从$p_{\boldsymbol{x}}$中sample出$\boldsymbol{x}$，经过变换$f$得到$\boldsymbol{y}$，$\boldsymbol{y}=f(\boldsymbol{x})$；
   2. Evaluating模型的概率分布，使用公式$p_{\boldsymbol y}(\boldsymbol y) = p_{\boldsymbol x}(\boldsymbol x) \cdot |\det\left(J_{T}(\boldsymbol x)\right)|^{-1}$。

#### 1.1.3. Autoregressive flows

#### 1.1.4. low-rank flows

#### 1.1.5. Linear flows

#### 1.1.6. Residual flows


### 1.2. Continuous Normalizing Flows

一个比较直觉性的结论是，Jacobian的结构越复杂，模型的表达能力就越强，但相应的计算行列式的复杂度也会变高。从Jacobian的结构来看，residual flow的表达能力是最强的，它具有下面的形式:


$$f_k(x) = x + \delta u_k(x)$$


则，对于连续的变化$f_k \circ f_{k-1} \circ \dots \circ f_{1}$，有($f_0=x_0$为输入采样数据)：


$$\frac{f_k(x)-f_{k-1}(x)}{\delta} = u_k(f_{k-1})$$


假如标准化流有无数个连续的变换，即经过了无穷多个step（$k\rightarrow \infty$）的transformer，若把step记为$s$，间隔为$\delta$，则有


$$\frac{df_s}{ds}=\lim_{\delta \rightarrow 0}\frac{f_s(x)-f_{s-\delta}(x)}{\delta} = u_s(f_{s})$$


这时候, $u$是一个是时间依赖的矢量场, 将$f$重写为$\phi:[0,1]\times \mathbb{R}^b\rightarrow  \mathbb{R}^b$，则有：


$$\frac{d\phi_s(x)}{ds}=u_s(\phi_s(x)), \quad \phi_0(x) = x_0$$


假设$u$有神经网络近似$v_{\theta}(\phi_s)$（或者是$v_{\theta}(s,\phi_0(x))$，通常情况下$\phi_s$是由$\phi_0$通过与时间$s$和随机噪声相关噪声构建）, 通过求积分来得到变换的结果:


$$\phi_t(x) = \phi_0 + \int_0^t v_{\theta}(s,\phi_0(x)) ds = x_0 + \int_0^t v_{\theta}(s,x_0) ds$$


$$\phi(x) = \phi_0 + \int_0^1 v_{\theta}(t,\phi_0(x)) dt = x_0 + \int_0^1 v_{\theta}(t,x_0) dt$$


### 1.3. Flow Matching

通常flow matching 不用真实动力学，而是构造一个**插值路径**：


$$x_1 ∼ p_{\text{data}}$$


$$x_0 ∼ p_{\text{noise}}$$


最常见的是线性插值（residual flow）：


$$x_s = (1-s)x_0 + sx_1 = x_0 + s(x_1-x_0)$$


则$u_s$为


$$\frac{dx_s}{dt} = x_1 - x_0$$


$$v = x_1 - x_0$$


因此通常约束函数为：


$$||v_{\theta}(\cdot) - v ||$$


推理时候则基于：


$$\phi(x) = \phi_0 + \int_0^1 v_{\theta}(\cdot) dt = x_0 + \int_0^1 v_{\theta}(\cdot) dt$$


进行计算。

---

## Reference

[1]:[笔记｜Normalizing Flow 理论与实现（一）：基础理论](https://littlenyima.github.io/posts/12-basic-concepts-of-normalizing-flow/index.html)

[2]:[Normalizing Flows入门(中)](https://mp.weixin.qq.com/s?__biz=MzU0NTYxODExMw==&mid=2247484205&idx=1&sn=0fa8e54366ed99a2fd0c04c036448b81&chksm=fb6b6283cc1ceb95f791242285ee2e094bc34fddc518db09b3588eb987db10b93a4ac24e30a8&cur_album_id=1709890645839937538&scene=189#wechat_redirect)

[3]:[流匹配（Flow Matching）](https://blog.csdn.net/yuan18710903822/article/details/146295963?utm_medium=distribute.pc_relevant.none-task-blog-2~default~baidujs_baidulandingword~default-0-146295963-blog-144564776.235%5Ev43%5Epc_blog_bottom_relevance_base7&spm=1001.2101.3001.4242.1&utm_relevant_index=2)
