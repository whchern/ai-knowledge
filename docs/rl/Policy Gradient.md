---
title: "Policy Gradient"
order: 0
updated: 2026-03-18
---

## 策略梯度(Vanilla Policy Gradient Methods)

策略梯度方法有三个基本组成部分：演员（Actor）、环境和奖励函数，演员可以采取各种可能的动作与环境交互，在交互的过程中环境会依据当前环境状态和演员的动作给出相应的奖励（Reward），并修改自身状态。演员的目的就在于调整策略（Policy），即根据环境信息决定采取什么动作以最大化奖励。

- **概念&符号定义：**

1. 状态：$s_t$
2. 策略函数：$\pi_\theta$
3. 动作：$a_t$，$\pi_\theta(s_t)=a_t$
4. 奖励函数：$r(s_t, a_t)$
5. 轨迹(Trajectory) ：$\tau$。在这一交互过程中，定义环境状态$s_i$和演员动作$a_i$组成的序列为轨迹，$\tau=\{s_1,a_1,s_2,a_2,\cdots,s_T,a_T\}$。给定策略函数参数$\theta$，可以计算某条轨迹发生的概率$p_{\theta}(\tau)$为:  


$$\begin{aligned}p_{\theta}(\tau)&=p\left(s_1\right)p_\theta\left(a_1|s_1\right)p\left(s_2|s_1,a_1\right)p_\theta\left(a_2|s_2\right)p\left(s_3|s_2,a_2\right)\cdots\\&=p\left(s_1\right)\prod_{t=1}^Tp_\theta\left(a_t|s_t\right)p\left(s_{t+1}|s_t,a_t\right)\end{aligned}$$


1. 回报 (Return)：$R(\tau)$，给定轨迹$\tau$，累计奖励为回报$R(\tau)=\sum_{t=1}^Tr_t$。回报并非是一个标量值，因为**演员采取哪一个动作$p\left(s_{t+1}|s_t,a_t\right)$ 以及环境转移到哪一个状态$p\left(s_{t+1}|s_{t},a_{t}\right)$均以概率形式发生**，因此轨迹$\tau$和对应回报$R(\tau)$均为随机变量，只能计算回报的期望：


$$\bar{R}_\theta=\sum_\tau R(\tau)p_\theta(\tau)=\mathbb{E}_{\tau\sim p_\theta(\tau)}[R(\tau)]$$


其中$\bar{R}_\theta$表示使用参数为$\theta$的策略与环境交互的期望回报，轨迹$\tau$服从$p_\theta(\tau)$的概率分布。

一次完整的交互过程如图所示，环境初始状态为$s_1$，演员依据初始状态$s_1$采取动作$a_1$，奖励函数依据$(s_1,a_1)$给出奖励$r_1$，环境接受动作$a_1$的影响修改自身状态为$s_2$，如此不断重复这一过程直到交互结束。

![](/assets/AuEfbpp9JoCuPnxwEEnc0Kw6nPh.png)

给定一条轨迹，回报总是固定的，因此只能调整策略函数参数$\theta$**使得高回报的轨迹发生概率尽可能大**，而低回报的轨迹发生概率尽可能小。为了优化参数$\theta$，可以使用**梯度上升方法**，优化$\theta$使得期望回报$\bar{R}_\theta$尽可能大：


$$\begin{equation}\nabla\bar{R}_\theta=\sum_\tau R(\tau)\nabla p_\theta(\tau)\end{equation}$$


观察上式可以注意到，只有$\nabla p_\theta(\tau)$与$\theta$有关。考虑到$p_\theta(\tau)$多个概率值的连乘，难以进行梯度优化，因此将$\nabla p_\theta(\tau)$转化为$\nabla\log p_\theta(\tau)$的形式使之易于计算。可以得到如下等式：


$$\nabla\log f(x)=\frac{1}{f(x)}\nabla f(x)\Longrightarrow\nabla f(x)=f(x)\nabla\log f(x)$$


根据$\nabla p_\theta(\tau)=p_\theta(\tau)\nabla\log p_\theta(\tau)$，带入公式(1)可得：


$$\begin{aligned}\nabla\bar{R}_{\theta}&=\sum_{\tau}R(\tau)\nabla p_{\theta}(\tau)\\&=\sum_{\tau}R(\tau)p_{\theta}(\tau)\nabla\log p_{\theta}(\tau)\\&=\mathbb{E}_{\tau\sim p_{\theta}(\tau)}\left[R(\tau)\nabla\log p_{\theta}(\tau)\right]\end{aligned}$$


在上式基础上，将$p_\theta(\tau)$的表达式带入$\nabla\log p_\theta(\tau)$，可以继续推导得到：


$$\begin{aligned}\nabla\log p_\theta(\tau)&=\nabla\left(\log p(s_1)+\sum_{t=1}^T\log p_\theta(a_t|s_t)+\sum_{t=1}^T\log p(s_{t+1}|s_t,a_t)\right)\\&=\nabla\log p(s_1)+\nabla\sum_{t=1}^T\log p_\theta(a_t|s_t)+\nabla\sum_{t=1}^T\log p(s_{t+1}|s_t,a_t)\\&=\nabla\sum_{t=1}^T\log p_\theta(a_t|s_t)\\&=\sum_{t=1}^T\nabla\log p_\theta(a_t|s_t)\end{aligned}$$


对策略函数参数$\theta$求梯度，而$p(s_1)$和$p(s_{t+1}|s_t,a_t)$由环境决定，与策略函数参数$\theta$无关，因此这两项的梯度为 0。则：


$$\begin{aligned}\nabla\bar{R}_{\theta}& =\mathbb{E}_{\tau\sim p_{\theta}(\tau)}\left[R(\tau)\nabla\log p_{\theta}(\tau)\right] \\&=\mathbb{E}_{\tau\sim p_\theta(\tau)}\left[R(\tau)\sum_{t=1}^T\nabla\log p_\theta(a_t|s_t)\right]\end{aligned}$$


由于期望无法直接计算，因此在实践中，通常是从概率分布$p_\theta(\tau)$中采样$N$条轨迹近似计算期望：


$$\begin{aligned}\nabla\bar{R}_{\theta}&=\mathbb{E}_{\tau\sim p_\theta(\tau)}\left[R(\tau)\sum_{t=1}^T\nabla\log p_\theta(a_t|s_t)\right]\\&\approx\frac1N\sum_{n=1}^NR\left(\tau^n\right)\sum_{t=1}^{T_n}\nabla\log p_\theta\left(a_t^n\mid s_t^n\right)\\&=\frac1N\sum_{n=1}^N\sum_{t=1}^{T_n}R\left(\tau^n\right)\nabla\log p_\theta\left(a_t^n\mid s_t^n\right)\end{aligned}$$


上式中的$R(\tau^n)$指示$p_\theta\left(a_t^n\mid s_t^n\right)$的调整方向和大小。当$R(\tau^n)$为正，说明给定$s_t^n$状态下，动作$a_t^n$能够获得正回报，因此梯度上升会使得概率$p_\theta\left(a_t^n\mid s_t^n\right)$增大，即策略更有可能在$s_t^n$状态下采取动作$a_t^n$；反之则说明动作会受到惩罚，相应地策略会减少在$s_t^n$状态下采取动作$a_t^n$的概率。

可以使用学习率为$\eta$的梯度上升方法优化策略参数$\theta$,使之能够获得更高的回报：


$$\theta\leftarrow\theta+\eta\nabla\bar{R}_\theta$$


> 计算上，首先要先收集大量的`s-a`对（pair），以及`s`跟`a`在跟环境互动的时候，得到的奖励。具体实现需要智能体，它的参数是*θ*，去与环境做互动，采样大量的数据对。
> 
> 把采样到的数据代到梯度公式里面，计算梯度（对采样到的数据中的每一个`s-a`的对计算对数概率，即计算在某一个状态采取某一个动作的对数概率，对它取梯度，再将梯度乘一个权重（奖励））更新模型。

![](/assets/W8QsbKFZIoaimkxta4xcBZq2nXb.png)

### 策略梯度存在问题

1. <strong>在实践中往往会出现这样的情况，即回报总是正的。</strong>这样一来$R(\tau^n)$项总是正的，因此会总是提升策略在$s_t^n$状态下采取动作$a_t^n$的概率。但是为了保证在$s_t^n$状态下所有可能动作的概率和为1，因此在**提升概率之后会做归一化**。结果就是那些提升幅度比较小的动作概率最终会下降，如图所示，由于动作a, c 的概率提升更多，尽管动作b的概率也会提升，但经过归一化后动作b概率会下降。

![](/assets/BSlGb4j1RonQEHxkPJUcF77KnDc.png)

由于动作b获得的回报相对更小，所以获得更低的概率，似乎上述过程没有什么问题。但是这是在理想情况下而言的，**在实际计算梯度的时候，总是采样有限的$N$条轨迹来更新参数$\theta$， 所以某些状态-动作对可能不会被采样到。因而会造成训练过程的不稳定。**

![](/assets/Sy1TbzSrpoes8MxlTRLcmLaTnjf.png)

解决这个问题的方法是**在回报项$R(\tau^n)$上减去一个基线 (Baseline) $b$，使得这一项的期望为0，** <strong>这样在实际更新的时候概率值更新会有正有负，最终概率更新幅度之和大致为 0。</strong>从而避免因为某些动作没有被采样而动作概率下降的问题。回报的梯度如下所示：


$$\nabla\bar{R}_{\theta}\approx\frac{1}{N}\sum_{n=1}^{N}\sum_{t=1}^{T_{n}}\left(R\left(\tau^{n}\right)-b\right)\nabla\log p_{\theta}\left(a_{t}^{n}\mid s_{t}^{n}\right)$$


其中$b=\mathbb{E}_{\tau\sim p_\theta(\tau)}R\left(\tau\right)$，即回报的期望。这一项在实践中常用的计算方法是，**在训练过程中记录历史$R\left(\tau^{n}\right)$的均值用以估计回报的期望。**

1. $\forall t\in[1,T],\nabla\log p_\theta(a_t^n\mid s_t^n)$的权重始终为$R\left(\tau^n\right)$，这意味着在一条轨迹中所有的动作都**具有同样的价值**。然而从直觉上来看，一条轨迹中一般不会所有的动作都是好的，而是有些动作好，而另外一些动作差。以相同的方式更新概率，会造成训练的不稳定。因此有必要为每个动作赋予其所应得的奖励。考虑到交互过程中<strong>演员采取某一动作只会对之后的状态产生影响，而不会对之前的有影响。</strong>因此，不必令每个动作的权重都为全部奖励之和$R\left(\tau^n\right)=\sum_{t^{\prime}=1}^{T_n}r_{t^{\prime}}^n$，而只需要累计在当前动作之后的奖励之和$\sum_{t^{\prime}=t}^{T_n}r_{t^{\prime}}^n$。

另一个直觉是，**当前动作会对时间较近的状态影响大，时间较远的影响小**。因此，**在计算累计奖励的时候，对于未来较遥远的奖励应该予以折扣**，即$\sum_{t^{\prime}=t}^{T_n}\gamma^{t^{\prime}-t}r_{t^{\prime}\circ}$其中$\gamma\in[0,1]$是折扣因子，随着时间间隔增大，奖励的折扣也越大。最终，将回报的梯度表示如下形式：


$$\nabla\bar{R}_{\theta}\approx\frac{1}{N}\sum_{n=1}^{N}\sum_{t=1}^{T_{n}}\left(\sum_{t'=t}^{T_{n}}\gamma^{t'-t}r_{t'}^{n}-b\right)\nabla\log p_{\theta}\left(a_{t}^{n}\mid s_{t}^{n}\right)$$
