---
title: "RL4LLM"
order: 3
updated: 2026-03-31
---

## RLHF(Reinforcement Learning from Human Feedback)


**思想：使用强化学习的方式直接优化带有人类反馈的语言模型。**


RLHF 使得在一般文本数据语料库上训练的语言模型能和复杂的人类价值观对齐。

### RLHF 技术分解

1. RLHF 是一项涉及多个模型和不同训练阶段的复杂概念，按三个步骤分解：

   1. 通过收集数据（问题prompt+人工提供回答），对语言模型进行**有监督微调（Supervised Fine-Tuning, SFT）。**
   2. 对训练的模型提供问题prompt，使其预测多个答案，让人标准答案好坏顺序，获取排序标注。聚合问答数据并训练一个**奖励模型 (Reward Model，RM)**，对给定的prompt输入生成多个答案的reward，满足人工标注的排序关系 ；
   3. 用<strong>强化学习 (RL) 方式微调语言模型，</strong>每次对语言模型生成的回答用RM进行打分，微调语言模型。

![](/assets/nlp/LLM/Training Strategy/RL4LLM/01.png)


1. RLHF主要分为**奖励模型训练**和<strong>近端策略优化(PPO)</strong>两个模块。

- 奖励模型通过由人类反馈标注的偏好数据来学习人类的偏好，判断模型回复的有用性以及保证内容的无害性。
- 近端策略优化可以根据奖励模型获得的反馈优化模型，通过不断的迭代，让模型探索和发现更符合人类偏好的回复策略。涉及到四个模型：

  1. **策略模型（PolicyModel）**，**待微调大语言模型**，生成prompt的回复。
  2. **奖励模型（RewardModel）**，输出奖励分数来评估回复质量的好坏。
  3. **评论模型/价值模型（CriticModel）**，来预测回复的好坏，可以在训练过程中实时调整模型，选择对未来累积收益最大的行为。该模型应用于广义优势估计中的状态价值。
  4. **参考模型（Reference Model）**，提供了一个SFT模型的备份，帮助模型不会出现过于极端的变化。

![近端策略优化算法实施流程](/assets/nlp/LLM/Training Strategy/RL4LLM/02.png)

近端策略优化的实施流程：

1. <strong>环境采样：</strong>策略模型基于给定输入生成一系列的回复，奖励模型则对这些回复进行打分获得奖励。
2. <strong>优势估计：</strong>利用评论模型预测生成回复的未来累积奖励，并借助<strong>广义优势估计（Generalized  Advantage Estimation，GAE）</strong>算法来估计优势函数，能够有助于更准确地评估每次行动的好处。
3. <strong>优化调整：</strong>使用优势函数来优化和调整策略模型，同时利用参考模型确保更新的策略不会有太大的变化，从而维持模型的稳定性。

## 奖励模型训练

奖励模型通常也采用基于Transformer架构的预训练语言模型。**在奖励模型中，移除最后一个非嵌入层(softmax层)，并在最终的Transformer层上叠加了一个额外的线性层**。**无论输入的是何种文本，奖励模型都能为文本序列中的最后一个标记分配一个标量奖励值，样本质量越高，奖励值越大**。

#### 模型损失

模型采用**Pairwise Ranking Loss**对数据进行约束，具体，对于每一个排序对$(y_{w},y_{l})$，$y_{w}$排在$y_{l}$前面（$y_{w}$比$y_{l}$好），损失函数希望$y_{w}$的奖励比$y_{l}$大，损失函数定义为：


$$loss\left(\theta\right)=-\frac{1}{\binom{K}{2}}E_{(x,y_{w},y_{l})\sim D}\left[\log\left(\sigma\left(r_{\theta}\left(x,y_{w}\right)-r_{\theta}\left(x,y_{l}\right)\right)\right)\right]$$


其中$\sigma$是sigmoid函数，$K$为对应prompt的回答排序集大小，除掉排序对的组合个数避免$K$的大小影响。损失函数中应用了负对数损失，最小化上述损失函数意味着最大化$r_{\theta}\left(x,y_{w}\right)-r_{\theta}\left(x,y_{l}\right)$的差距。

- **引入模仿学习**

在模仿学习中，训练数据包含了输入和相应的期望输出，即人工生成的正确答案。模型的目标是学习从输入到输出的映射，以便能够在类似的输入上生成类似的输出。这种方法对于每一对输出，都首选在输出上引入了自回归的语言模型损失，从而使得模型能够在每个句子对中模仿出首选的输出。在实际操作中，**在语言模型损失上引入了系数$\beta_{rm}$，以调节其影响**。可以得到如下的奖励模型损失：


$$\mathcal{L}\left(\psi\right)=-\lambda\mathbb{E}_{(x,y_w,y_l)\thicksim\mathcal{D}_m}\left[\log\sigma\left(r\left(x,y_w\right)-r\left(x,y_l\right)\right)\right]+\beta_{\mathrm{rm}}\mathbb{E}_{(x,y_w)\thicksim\mathcal{D}_{\mathrm{rm}}}\left[\log\left(r^{\prime}\left(x,y_w\right)\right)\right]$$


其中$\mathcal{D}_\mathrm{rm}$表示训练数据集的经验分布。**$r^\prime$是与$r$相同的模型，只有最顶层的线性层与$r$有所不同**， **该线性层的维度与词汇表的大小相对应。在$r^\prime$模型中，$r^\prime\left(x,y_w\right)$表示在给定输入提示$x$和首选输出$y_w$的条件下的似然概率，这个似然概率表达了模型生成给定输出的可能性。**

> 如果只用第一项：
> 
> - reward model 可能把所有好回答都打超高分
> - 但模型本身并没有学会 “如何为好回答建模”
> - 它的输出分数结构可能很乱，**不具备语言生成概率的意义**
> 
> 引入第二项，就是让模型保持对真实回答 $y$ 的语言概率建模能力：
> 

$$\mathbb{E}\left[\log r'(x,y_w)\right]$$

> 
> 
> 这项是一个 **标准的语言模型 log-likelihood loss**：
> 
> - $r′$ 是和$r$ 共享大部分参数的语言模型（均可训练）
> - 它输出的是：给定 $x$，生成 $y_w$ 的概率
> - 所以这项等价于：把 reward model 的底层网络用作语言建模
> 
> $β$ 就是控制这项损失的 **权重系数**


**本质上是让模型输出首选项的概率最大，模仿首选项的输出内容。**


- **引入惩罚机制**

该附加项基于学习得到的强化学习策略$\pi_\mathrm{\phi}^\mathrm{RL}$与初始监督模型$\pi^\mathrm{SFT}$之间的 Kullback-Leibler(KL)散度，从而引入了一种惩罚机制。总奖励通过如下方式表达：


$$r_{\mathrm{total}}=r\left(x,y\right)-\eta\text{KL}\left(\pi_{\phi}^{\mathrm{RL}}\left(y|x\right),\pi^{\mathrm{SFT}}\left(y|x\right)\right)$$


其中$\eta$代表 KL 奖励系数，它用于调整 KL 惩罚的强度。这个KL 散度项在这里发挥着两个作用：

- 作为一个熵奖励，促进了在策略空间中的探索，避免了策略过早地收敛到单一模式。
- 确保强化学习策略的输出不会与奖励模型在训练阶段遇到的样本产生明显的偏差， 从而维持了学习过程的稳定性和一致性。

这种 KL 惩罚机制在整个学习过程中起到了平衡和引导的作用，有助于取得更加稳健和可靠的训练效果。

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

![](/assets/nlp/LLM/Training Strategy/RL4LLM/03.png)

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

![](/assets/nlp/LLM/Training Strategy/RL4LLM/04.png)

### 策略梯度存在问题

1. <strong>在实践中往往会出现这样的情况，即回报总是正的。</strong>这样一来$R(\tau^n)$项总是正的，因此会总是提升策略在$s_t^n$状态下采取动作$a_t^n$的概率。但是为了保证在$s_t^n$状态下所有可能动作的概率和为1，因此在**提升概率之后会做归一化**。结果就是那些提升幅度比较小的动作概率最终会下降，如图所示，由于动作a, c 的概率提升更多，尽管动作b的概率也会提升，但经过归一化后动作b概率会下降。

![](/assets/nlp/LLM/Training Strategy/RL4LLM/05.png)

由于动作b获得的回报相对更小，所以获得更低的概率，似乎上述过程没有什么问题。但是这是在理想情况下而言的，**在实际计算梯度的时候，总是采样有限的$N$条轨迹来更新参数$\theta$， 所以某些状态-动作对可能不会被采样到。因而会造成训练过程的不稳定。**

![](/assets/nlp/LLM/Training Strategy/RL4LLM/06.png)

解决这个问题的方法是**在回报项$R(\tau^n)$上减去一个基线 (Baseline) $b$，使得这一项的期望为0，** <strong>这样在实际更新的时候概率值更新会有正有负，最终概率更新幅度之和大致为 0。</strong>从而避免因为某些动作没有被采样而动作概率下降的问题。回报的梯度如下所示：


$$\nabla\bar{R}_{\theta}\approx\frac{1}{N}\sum_{n=1}^{N}\sum_{t=1}^{T_{n}}\left(R\left(\tau^{n}\right)-b\right)\nabla\log p_{\theta}\left(a_{t}^{n}\mid s_{t}^{n}\right)$$


其中$b=\mathbb{E}_{\tau\sim p_\theta(\tau)}R\left(\tau\right)$，即回报的期望。这一项在实践中常用的计算方法是，**在训练过程中记录历史$R\left(\tau^{n}\right)$的均值用以估计回报的期望。**

1. $\forall t\in[1,T],\nabla\log p_\theta(a_t^n\mid s_t^n)$的权重始终为$R\left(\tau^n\right)$，这意味着在一条轨迹中所有的动作都**具有同样的价值**。然而从直觉上来看，一条轨迹中一般不会所有的动作都是好的，而是有些动作好，而另外一些动作差。以相同的方式更新概率，会造成训练的不稳定。因此有必要为每个动作赋予其所应得的奖励。考虑到交互过程中<strong>演员采取某一动作只会对之后的状态产生影响，而不会对之前的有影响。</strong>因此，不必令每个动作的权重都为全部奖励之和$R\left(\tau^n\right)=\sum_{t^{\prime}=1}^{T_n}r_{t^{\prime}}^n$，而只需要累计在当前动作之后的奖励之和$\sum_{t^{\prime}=t}^{T_n}r_{t^{\prime}}^n$。

另一个直觉是，**当前动作会对时间较近的状态影响大，时间较远的影响小**。因此，**在计算累计奖励的时候，对于未来较遥远的奖励应该予以折扣**，即$\sum_{t^{\prime}=t}^{T_n}\gamma^{t^{\prime}-t}r_{t^{\prime}\circ}$其中$\gamma\in[0,1]$是折扣因子，随着时间间隔增大，奖励的折扣也越大。最终，将回报的梯度表示如下形式：


$$\nabla\bar{R}_{\theta}\approx\frac{1}{N}\sum_{n=1}^{N}\sum_{t=1}^{T_{n}}\left(\sum_{t'=t}^{T_{n}}\gamma^{t'-t}r_{t'}^{n}-b\right)\nabla\log p_{\theta}\left(a_{t}^{n}\mid s_{t}^{n}\right)$$


## 广义优势估计（Generalized advantage Estimation，GAE）

- **定义：**

1. 动作价值（ActionValue）：$Q(s_t,a_t) =\sum_{t'=t}^{T_{n}}\gamma^{t'-t}r_{t'}^{n}$，采取动作$a_t$之后获得的奖励预估。
2. 状态价值（StateValue）：$V(s) = b=\mathbb{E}_{a\sim p_\theta(a|s)}Q(s,a)$，动作价值的期望。
3. 优势函数：$A(s,a)=Q(s,a)−V(s)$。梯度权重抽象为$Q(s,a)−V(s)$，$Q(s,a)−V(s)$可以理解为采取特定动作$a$相比较于随机一个动作的优势（Advantage）。优势越大，说明采取动作$a$要比其他可能动作更好

给定状态$s_t$和动作$a_t$，根据**动作价值**的定义可以得到其**无偏形式**是$Q(s_t,a_t)=\sum_{t^{\prime}=t}^T\gamma^{t^{\prime}-t}r_{t^{\prime}}$。**状态价值**的**无偏形式**是$V(s_t)=\mathbb{E}\left[\sum_{t^{\prime}=t}^T\gamma^{t^{\prime}-t}r_t^{\prime}\right]$，即动作价值的期望。由于状态价值函数是期望，难以计算。一般使用一个神经网络来拟合状态价值函数，即$V_\phi(s)\approx V(s)$，其中$\phi$为神经网。采用均方误差：


$$\mathcal{L}(\phi)=\mathbb{E}_t\left[\|V_\phi(s_t)-\sum_{t'=t}^T\gamma^{t'-t}r_{t'}\|^2\right]$$


> Value model = 基于 Transformer 语言模型（**并行输出**） + 一个 **Value Head**
> 
> - 通用做法是从 SFT/RM 初始化基线模型
> - 保留 transformer 的隐藏层（self-attention, feed-forward）
> - 在最后一层隐藏状态上加一个线性层（value head）

- <strong>蒙特卡洛方法（MonteCarlo Methods，MC）采样：</strong>从环境中采样完整的一次交互过程。蒙特卡洛从环境中采样得到的真实样本，因而是无偏的。然而**由于其需要采样很多步，并将多步的结果累计，这会造成动作价值的方差很大**，不利于收敛和稳定。
- <strong>时序差分（TemporalDifference，TD）：</strong>为了减少方差、可以不必采样未来的很多步，而只采样一步。对于一步之后的很多步结果则使用状态价值函数进行估计，即$Q(s_t,a_t)=r_t+\gamma V(s_{t+1})$。只要$V(s_t)$是无偏的，那么动作价值：


$$\begin{aligned}\mathbb{E}\left[r_t+\gamma V(s_{t+1})\right]&=\mathbb{E}\left[r_t+\gamma\mathbb{E}\left[\sum_{t'=t+1}^T\gamma^{t'-t-1}r_{t'}\right]\right]\\&=\mathbb{E}\left[r_t+\gamma\sum_{t'=t+1}^T\gamma^{t'-t-1}r_{t'}\right]\\&=\mathbb{E}\left[r_t+\sum_{t'=t+1}^T\gamma^{t'-t}r_{t'}\right]\\&=\mathbb{E}\left[\sum_{t'=t}^T\gamma^{t'-t}r_{t'}\right]\end{aligned}$$


然而前面使用了$V_\phi(s_t)$来近似$V(s_t)$，这就会造成 $r_t+\gamma V_\phi(s_{t+1})$ 有较高的偏差。但毕竟只采样了一步奖励，因此其方差较低。

类似地可以采样$k$步奖励，即$Q^k(s_t,a_t)=r_t+\gamma r_{t+1}+\cdots\gamma^{k-1}r_{t+k-1}+\gamma^kV(s_{t+k})$。随着$k$增大，这个结果也愈加趋向于蒙特卡洛方法。因此，从蒙特卡洛方法到时序差分，方差逐渐减小、偏差逐渐增大。$k$步优势可以为：


$$A_t^k=r_t+\gamma r_{t+1}+\cdots+\gamma^{k-1}r_{t+k-1}+\gamma^kV(s_{t+k})-V(s_t)$$


**蒙特卡洛方法高方差、无偏差，而时序差分低方差、高偏差。**


- <strong>广义优势估计（Generalized advantage Estimation，GAE）：</strong>为了权衡方差与偏差，广义优势估计方法将优势函数定义$k$步优势的指数平均：


$$A_t^{GAE(\gamma,\lambda)}=(1-\lambda)(A_t^1+\lambda A_t^2+\lambda^2A_t^3+\cdots)$$


这样就能够同时利用蒙特卡洛方法和时序差分的优势，从而使得广义优势估计具有低方差、低偏差的好处。因此广义优势估计被广泛地运用于策略梯度方法中。 

上述广义优势估计的形式难以计算，需要求解多个$k$步优势值，计算复杂度非常高。因此有必要引入优化。需要对$k$步优势的计算方法进行改写。定义TD误差(TD-error) $\delta_{t}=r_{t}+\gamma V(s_{t+1})-V(s_{t})$，可以将$k$步优势$A_t^k$转化为：


$$\begin{aligned}A_{t}^{k}=&r_{t}+\gamma r_{t+1}+\cdots+\gamma^{k-1}r_{t+k-1}+\gamma^{k}V(s_{t+k})-V(s_{t})\\=&r_{t}-V(s_{t})+\gamma r_{t+1}+(\gamma V(s_{t+1})-\gamma V(s_{t+1}))+\cdots\\&+\gamma^{k-1}r_{t+k-1}+(\gamma^{k-1}V(s_{t+k-1})-\gamma^{k-1}V(s_{t+k-1}))+\gamma^{k}V(s_{t+k})\\=&(r_{t}+\gamma V(s_{t+1})-V(s_{t}))+(\gamma r_{t+1}+\gamma^{2}V(s_{t+2})-\gamma V(s_{t+1}))+\cdots\\&+(\gamma^{k-1}r_{t+k-1}+\gamma^{k}V(s_{t+k})-\gamma^{k-1}V(s_{t+k-1}))\\=&\delta_{t}+\gamma\delta_{t+1}+\cdots+\gamma^{k-1}\delta_{t+k-1}\\=&\sum_{l=1}^{k}\gamma^{l-1}\delta_{t+l-1}\end{aligned}$$


通过上式将$k$步优势转化为计算每一步的 TD 误差，然后将上述结果带入到原公式中，可以得到：


$$\begin{aligned}A_{t}^{GAE(\gamma,\lambda)}=&(1-\lambda)(A_{t}^{1}+\lambda A_{t}^{2}+\lambda^{2}A_{t}^{3}+\cdots)\\=&(1-\lambda)(\delta_{t}+\lambda(\delta_{t}+\gamma\delta_{t+1})+\lambda^{2}(\delta_{t}+\gamma\delta_{t+1}+\gamma^{2}\delta_{t+2})+\cdots)\\=&(1-\lambda)(\delta_{t}(1+\lambda+\lambda^{2}+\cdots)+\gamma\delta_{t+1}(\lambda+\lambda^{2}+\lambda^{3}+\ldots)\\&+\gamma^{2}\delta_{t+2}(\lambda^{2}+\lambda^{3}+\lambda^{4}+\ldots)+\ldots)\\=&(1-\lambda)(\delta_{t}(\frac{1}{1-\lambda})+\gamma\delta_{t+1}(\frac{\lambda}{1-\lambda})+\gamma^{2}\delta_{t+2}(\frac{\lambda^{2}}{1-\lambda})+\ldots)\\=&\sum_{l=0}^{\infty}(\gamma\lambda)^{l}\delta_{l+l}\end{aligned}$$


递推公式：$A_{t}^{GAE(\gamma,\lambda)}=\delta_{t}+\gamma \lambda A_{t+1}^{GAE(\gamma,\lambda)}$

**GAE 的定义在高偏差(当$\lambda=0$时)和高方差(当$\lambda=1$时)的估计之间平滑地插值，有效地管理着这种权衡。**


$$GAE(\gamma,0):\quad A_t=\delta_t=r_t+\gamma V(s_{t+1})-V(s_t)$$


$$GAE(\gamma,1):\quad A_t=\sum\limits_{l=0}^\infty\gamma^l\delta_{t+l}=\sum\limits_{l=0}^\infty\gamma^lr_{t+l}-V(s_t)$$


```Python
def compute_gae(rewards, values, dones, gamma=0.99, lam=0.95):
    """
    rewards: [T]  reward sequence
    values:  [T+1] value function estimates V(s_t)
    dones:   [T]  episode termination indicators (1 if done)
    returns: advantage estimates [T]
    """

    advantages = [0] * len(rewards)
    last_advantage = 0

    # 从最后一步往前循环
    for t in reversed(range(len(rewards))):
        next_value = values[t + 1]      # V(s_{t+1})
        delta = rewards[t] + gamma * next_value * (1 - dones[t]) - values[t]
        advantages[t] = last_advantage = delta + gamma * lam * (1 - dones[t]) * last_advantage

    return advantages
    
    
 # reward sequence 计算
if t == last_token_index:
    r_t = R(x,y)  # reward model 计算出的 scalar
else:
    r_t = 0

# 这么处理原因：
# 1. Reward model 评估是 sequence-level
# 2. Token-level reward 很难获取/不稳定
```

## 重**要性采样（Importance Sampling）**

假设随机变量$x$服从概率分布$p$，如果需要计算函数$f(x)$的期望，那么可以从分布$p$中采样得到若干数据$x_i$，然后使用如下公式进行近似计算：


$$E_{x\thicksim p}[f(x)]\approx\frac1N\sum_{i=1}^Nf(x^i)$$


如果$N$足够大，那么上式的结果将无限趋近于真实的期望。如果无法从分布$p$中采样，只能从分布$q$中采样$x^i$，由于是从另外一个分布中采样得到的$x^i$，就不能直接使用公式计算$E_x\sim p[f(x)]$，因为此时$x$服从分布$q$。需要对$E_x\sim p[f(x)]$加以变换：


$$\begin{aligned}E_{x\sim p}[f(x)]=\int f(x)p(x)\mathrm{d}x=\int f(x)\frac{p(x)}{q(x)}q(x)\mathrm{d}x&=\mathbb{E}_{x\sim q}[f(x)\frac{p(x)}{q(x)}],\\E_{x\sim p}[f(x)]&=\mathbb{E}_{x\sim q}[f(x)\frac{p(x)}{q(x)}]\end{aligned}$$


从$q$中每采样一个$x^i$并计算$f( x^i)$， 都需要乘上一个重要性权重$\frac {p( x^i) }{q( x^i) }$来修正这两个分布的差异，因此这种方法被称为重要性采样。 这样就可以实现从分布$q$中采样，但计算当$x$服从分布$p$时$f(x)$的期望。其中$q$可以是任何一个分布。

**尽管期望相同，但两者的方差有所差异：**


$$\begin{aligned}&E_{x\sim p}[f(x)]=E_{x\sim q}[f(x)\frac{p(x)}{q(x)}]\\&Var_{x\sim p}[f(x)]\neq Var_{x\sim q}[f(x)\frac{p(x)}{q(x)}]\end{aligned}$$


$$\begin{aligned}&\mathrm{Var}_{x\sim p}[f(x)]=E_{x\sim p}[f(x)^{2}]-\left(E_{x\sim p}[f(x)]\right)^{2} \\&Var_{x\sim q}[f(x)\frac{p(x)}{q(x)}]=E_{x\sim q}\left[\left(f(x)\frac{p(x)}{q(x)}\right)^{2}\right]-\left(E_{x\sim q}\left[f(x)\frac{p(x)}{q(x)}\right]\right)^{2} \\&\quad                       =E_{x\sim p}\left[f(x)^{2}\frac{p(x)}{q(x)}\right]-\left(E_{x\sim p}[f(x)]\right)^{2} \end{aligned}$$


**在实践中受制于采样次数有限，若p，q差异较大，计算出来的期望将出现较大差异。因此分布q不能够和p差距太大。**

![](/assets/nlp/LLM/Training Strategy/RL4LLM/07.png)

## Off-Policy

策略梯度在实际计算时，需要从环境中采样很多轨迹$\tau$，然后按照上述策略梯度公式（或者添加各种可能优化）对策略函数参数$\theta$进行更新。但是由于$\tau$是从概率分布$p_\theta(\tau)$中采样得到，**一旦策略函数参数$\theta$更新，那么概率分布$p_\theta(\tau)$就会发生变化，之前采样过的轨迹便不能再次利用。**所以策略梯度方法需要在不断地与环境交互中学习并采样新的历史数据，不能利用历史数据。因而这种方法的训练**效率低下**。

- <strong>同策略 （On-Policy）</strong>训练方法：策略梯度方法中，负责与环境交互的演员与负责学习的演员相同。
- <strong>异策略（Off-Policy）</strong>训练方法：将这两个演员分离，固定一个演员与环境交互而不更新它，而将交互得到的轨迹交由另外一个负责学习的演员训练。异策略的优势是可以**重复利用历史数据**，从而提升训练效率。

  > **经验重放池 (Experience Replay)**
  > 
  > - 每次与环境交互得到一个 transition $(s,a,r,s')$，把它存入一个缓冲池（Replay Buffer），在训练时随机从缓冲池采样 mini-batch 数据进行更新。
  > 
  > 这样不同时间收集的数据都可以被重复利用来**进行多次学习**。这样不仅提升了数据利用效率，还可以打破样本间的时间相关性，提高训练稳定性

![On-Policy&Off-Policy](/assets/nlp/LLM/Training Strategy/RL4LLM/08.png)

通过将重要性采样运用到策略函数更新，可以把同策略换成异策略。假设**负责学习的智能体策略为**$\pi_\theta$，**负责采样的智能体策略为**$\pi_{\theta′}$。对：


$$\nabla\bar{R}_{\theta}=\mathbb{E}_{\tau\thicksim p_\theta(\tau)}\left[R(\tau)\nabla\log p_\theta(\tau)\right]$$


$$\theta\leftarrow\theta+\eta\nabla\bar{R}_\theta$$


有：


$$\nabla\bar{R}_\theta=\mathbb{E}_{\tau\sim p_{\theta^{\prime}(\tau)}}\left[\frac{p_\theta(\tau)}{p_{\theta^{\prime}}(\tau)}R(\tau)\nabla\log p_\theta(\tau)\right]$$


**注意此策略梯度只更新$\pi_{\theta}$，而$\pi_{{\theta^{\prime}}}$并不更新，这样才能够不断地从$p_{{\theta^{\prime}}}$中采样轨迹，**从而使得$\pi_{\theta}$可以多次更新。则采用重要采样的梯度为：


$$\nabla\bar{R}_\theta=\mathbb{E}_{(s_t,a_t) \pi_{\theta^{\prime}}}[\frac{p_\theta(s_t,a_t)}{p_{\theta^{\prime}}(s_t,a_t)}A^{\theta\prime}(s_t,a_t)\nabla\log p_\theta (a_t\mid s_t)]$$


又因为：


$$p_\theta\left(s_t,a_t\right)=p_\theta\left(a_t|s_t\right)p_\theta(s_t)$$


$$p_{\theta^{\prime}}\left(s_t,a_t\right)=p_{\theta^{\prime}}\left(a_t|s_t\right)p_{\theta^{\prime}}(s_t)$$


**假定状态只和环境有关，而与具体策略无关**，即$p_\theta(s_t)\approx p_{\theta^{\prime}}(s_t)$。一个很直接的原因是这部分难以计算。而 $p_\theta\left(s_t|a_t\right)$和$p_{\theta^{\prime}}\left(s_t|a_t\right)$则易于计算。因此可以进一步将公式写成：


$$\nabla\bar{R}_\theta=\mathbb{E}_{(s_t,a_t)\:\pi_{\theta^{\prime}}}[\frac{p_\theta(a_t|s_t)}{p_{\theta^{\prime}}(a_t|s_t)}A^{\theta^{\prime}}(s_t,a_t)\nabla\log p_\theta\:(a_t\mid s_t)]$$


从上述式子的梯度形式反推原来的目标函数，可以得到如下公式：


$$J^{\theta'}(\theta)=\mathbb{E}_{(s_t,a_t)\sim\pi_{\theta'}}\left[\frac{p_\theta\left(a_t|s_t\right)}{p_{\theta'}\left(a_t|s_t\right)}A^{\theta'}\left(s_t,a_t\right)\right]$$


其中，$J^{\theta'}(\theta)$表示需要优化的目标函数，$\theta^\prime$代表使用$\pi_{\theta^{\prime}}$与环境交互，$\theta$代表要优化的参数。注意到当上式对$\theta$求梯度的时候，$p_{\theta^{\prime}}(a_t|s_t)$和$A^{\theta^{\prime}}\left(s_t,a_t\right)$都是常数，因而只需要求解$p_\theta\left(a_t|s_t\right)$的梯度：


$$\nabla p_\theta\left(a_t|s_t\right)=p_\theta\left(a_t|s_t\right)\nabla\log p_\theta\left(a_t|s_t\right)$$


将其带入原公式可得梯度$\nabla\bar{R}_\theta$。**重要性采样的一个重要的稳定性保证是分布$p$和分布$q$不能差别太多**，因此近端策略优化使用KL散度来约束$\theta$和$\theta^\prime$使之尽可能相似，形式化表示为：


$$J_\mathrm{PPO}^{\theta^{\prime}}(\theta)=J^{\theta^{\prime}}(\theta)-\beta\mathrm{KL}\left(\theta,\theta^{\prime}\right), \mathrm{KL}\left(\theta,\theta^{\prime}\right)=KL(p_\theta||p_{\theta'})=\sum p_\theta(x)\log\frac{p_\theta(x)}{p_{\theta'}(x)}$$


$$J^{\theta'}(\theta)=\mathbb{E}_{(s_t,a_t)\sim\pi_{\theta'}}\left[\frac{p_\theta\left(a_t\mid s_t\right)}{p_{\theta'}\left(a_t\mid s_t\right)}A^{\theta'}\left(s_t,a_t\right)\right]$$


需要注意的是，**这里并不是要保证$\theta$和$\theta^\prime$的参数的空间距离保持相似**，否则可以直接使用$L2$范数来约束。而是，**要保证$p_\theta\left(a_t|s_t\right)$和$p_{\theta^{\prime}}\left(a_t|s_t\right)$的表现相似，即要保证的是动作概率的相似**。这两者的差别在于，即使参数相似，其输出的动作也可能大相径庭。


**KL散度等于0意味着两个分布一致，愈大则两个分布差异愈大。**


## 信任域策略优化（Trust Region Policy Optimization, TRPO）

1. 硬约束方法是信任域策略优化（TRPO）的核心思想。它通过引入一个硬约束来限制新旧策略之间的KL散度，从而确保策略更新的幅度在一个合理的范围内。

- 目标函数：

TRPO的目标是最大化以下替代目标函数：


$$\underset{\theta}{\text{maximize}} \quad \hat{\mathbb{E}}_t \left[ \frac{p_\theta(a_t | s_t)}{p_{\theta_{\text{old}}}(a_t | s_t)} \hat{A}_t \right]$$


- 约束条件：TRPO引入了一个硬约束，限制新旧策略之间的KL散度：$\hat{\mathbb{E}}_t \left[ \text{KL} \left[ p_{\theta_{\text{old}}}(\cdot | s_t), p_\theta(\cdot | s_t) \right] \right] \leq \delta$其中：

  - $\delta$ 是一个小的正数，用于控制策略更新的幅度。
  - $\text{KL} \left[ p_{\theta_{\text{old}}}(\cdot | s_t), p_\theta(\cdot | s_t) \right]$ 是旧策略 $\pi_{\theta_{\text{old}}}$ 和新策略 $\pi_\theta$ 之间的KL散度。
- TRPO使用共轭梯度法（Conjugate Gradient Method）来近似求解这个带约束的优化问题。
- 由于硬约束的存在，TRPO能够确保每次策略更新都在信任域内，从而保持策略优化的稳定性。

1. KL惩罚方法是信任域方法的另一种实现方式。与硬约束方法不同，KL惩罚方法通过在目标函数中引入KL散度惩罚项来限制策略更新的幅度，而不是使用硬约束。

- 目标函数：


$$\underset{\theta}{\text{maximize}} \quad \hat{\mathbb{E}}_t \left[ \frac{p_\theta(a_t | s_t)}{p_{\theta_{\text{old}}}(a_t | s_t)} \hat{A}_t-\beta \cdot \text{KL} \left[ p_{\theta_{\text{old}}}(\cdot | s_t), p_\theta(\cdot | s_t) \right] \right]$$


其中：

 $\beta$ 是KL散度的惩罚系数，用于控制策略更新的幅度。

 当 $\beta$ 较大时，KL散度惩罚项会限制策略更新的幅度；当 $\beta$ 较小时，策略更新的幅度可以更大。

## 近端策略优化算法<strong>（ProximalPolicy Optimization, PPO）</strong>

近端策略优化算法是对策略梯度方法的改进，可以解决传统的策略梯度方法中存在的高方差、低数据效率、易发散等问题，从而提高了强化学 习算法的可靠性和适用性。

PPO 通过以下两种方式实现这一目标：

1. 裁剪概率比：限制策略更新的幅度，避免过大的策略变化。
2. 自适应KL惩罚：通过动态调整[KL散度](https://zhida.zhihu.com/search?content_id=253012395&content_type=Article&match_order=1&q=KL%E6%95%A3%E5%BA%A6&zhida_source=entity)的惩罚系数来控制策略更新的幅度。

### 近端策略优化惩罚 （PPO-Penalty）

PPO-Penalty 是用拉格朗日乘数法将KL散度的限制加入目标函数中，使其变为一个无约束的优化问题。算法首先初始化一个策略参数为$\theta_0$，多次迭代更新策略，并记录第$k$次迭代之后的策略为$\theta_k$。在每一次迭代中使用前一轮迭代的结果$\theta_k$与环境交互得到一系列数据，并用于本轮的策略参数更新（**实操的时候可以update多次后再更新$\theta_k$，再进行新一轮的采样。**）:


$$J_\mathrm{PPO}^{\theta^{k}}(\theta)=J^{\theta^{k}}(\theta)-\beta\mathrm{KL}\left(\theta,\theta^{k}\right)$$


其中第一项可以写为：


$$J^{\theta^k}(\theta)\approx\sum_{(s_t,a_t)}\frac{p_\theta\left(a_t\mid s_t\right)}{p_{\theta^k}\left(a_t\mid s_t\right)}A^{\theta^k}\left(s_t,a_t\right)$$


$\beta$是一个超参数，其值大小难以确定，一种方法是为KL散度设置一个区间$[KL_min,KL_{max}]$，在迭代的过程中不断更新 KL 散度前的系数。每一轮迭代之后如果$KL(\theta,\theta^k)>KL_{max}$则说明$\beta$约束力不够，因而增大$\beta$；反之则减小$\beta$。

### 近端策略优化裁剪（PPO-Clip）

PPO-Clip 算法则直接裁剪重要性权重，这样就可以**不需要计算KL散度**：


$$\begin{aligned}J_{\mathrm{PPO}2}^{\theta^k}(\theta)&\approx\sum_{(s_t,a_t)}\min\left(\frac{p_\theta\left(a_t|s_t\right)}{p_{\theta^k}\left(a_t|s_t\right)}A^{\theta^k}\left(s_t,a_t\right),\:\mathrm{clip}\left(\frac{p_\theta\left(a_t|s_t\right)}{p_{\theta^k}\left(a_t|s_t\right)},1-\varepsilon,1+\varepsilon\right)A^{\theta^k}\left(s_t,a_t\right)\right)\\\end{aligned}$$


其中$\varepsilon$是超参数，例如可以设置为0.1或者0.2。Clip 函数的意思是裁剪重要性权重的大小，如果超过了$1+\varepsilon$，那么Clip函数输出$1+\varepsilon$；如果在$[1-\varepsilon,1+\varepsilon]$之间则输出本来的权重；如果小于$1-\varepsilon$则输出$1-\varepsilon$。

![](/assets/nlp/LLM/Training Strategy/RL4LLM/09.png)

min函数将裁剪之后的优势与原来的优势比较，取较小的值最终参与优化，因而实际上重要性权重并不被固定地裁剪到$[1-\varepsilon,1+\varepsilon]$区间内，而是受到优势函数的正负号影响。这样做可以使得$p_\theta(a_t|s_t)$和$p_{\theta^k}(a_t|s_t)$尽可能减小差距。针对优势函数正负号分类来讨论。如图所示，**绿色线条为原始重要性权重，蓝色为裁剪后的权重，而红色则是在取min函数之后实际输出的重要性权重。**

![](/assets/nlp/LLM/Training Strategy/RL4LLM/10.png)

- 如果$A>0$，则需要增大对应状态-动作对的概率$p_\theta(a_t|s_t)$，但是如果$\frac{p_\theta(a_t|s_t)}{p_{\theta k}(a_t|s_t)}>1+\varepsilon$，意味着$p_\theta(a_t|s_t)$已经比$p_\theta^k(a_t|s_t)$大，那么就需要限制$p_\theta ( a_t| s_t)$增大的幅度，因此将重要性权重限制了上界。但是下界并不需要限制，因为如果$p_\theta(a_t|s_t)$比$p_{\theta^k}(a_t|s_t)$小，那么增大$p_\theta(a_t|s_t)$的概率正好符合需求。
- 如果$A<0$，那么需要减小$p_\theta(a_t|s_t)$，但是如果$\frac p\theta(a_t|s_t){p_{\theta^k}(a_t|s_t)}<1-\varepsilon$，意味着$p_\theta(a_t|s_t)$已经比$p_{\theta^k}(a_t|s_t)$小，那么就需要限制$p_\theta(a_t|s_t)$减小的幅度，因此将重要性权重限制了下界。

通过裁剪重要性权重，尽可能约束$p_\theta(a_t|s_t)$和$p_{\theta^k}(a_t|s_t)$的差异在合理范围内。

参考：https://zhuanlan.zhihu.com/p/19949917958

**在InstructGPT论文中PPO的目标函数定义**


$$\begin{aligned}\mathrm{objective}\left(\phi\right)=& E_{(x,y)\sim D_{\pi_{\phi}^{\mathrm{RL}}}}\left[r_{\theta}(x,y)-\beta\operatorname{log}\left(\pi_{\phi}^{\mathrm{RL}}(y\mid x)/\pi^{\mathrm{SFT}}(y\mid x)\right)\right]+ \\&\gamma E_{x\sim D_{\mathrm{pretrain}}}\left[\operatorname{log}(\pi_{\phi}^{\mathrm{RL}}(x))\right]\end{aligned}$$


$$r_{\theta}(x,y)=\frac{p_\theta(a_t | s_t)}{p_{\theta_{\text{old}}}(a_t | s_t)} \hat{A}_t$$


其中$\pi_\phi^\mathrm{RL}$ 是可学习的RL策略模型，一开始初始化为$\pi^\mathrm{SFT}$，$\pi^\mathrm{SFT}$是监督学习后的模型，**注意此时采样是从可学习模型中采样的**。$D_\mathrm{pretrain}$是预训练时候数据集分布，$\beta$为KL散度奖励系数，$\gamma$预训练语言模型的损失系数，控制模型不要太远离预训练语言模型。

## DPO, Direct Preference Optimization

[ref][【DPO】直接偏好优化 详细原理推导+快速上手实战](https://www.bilibili.com/video/BV1m8FnzpEXm/?buvid=XX8B7808A4A184DD0B84A4153D87D04FBB2B5&from_spmid=tm.recommend.0.0&is_story_h5=false&mid=iFcKWeh4tnL3%2B5For4AhMA%3D%3D&plat_id=114&share_from=ugc&share_medium=android&share_plat=android&share_session_id=9935d8a0-9c44-4e6d-957d-f0b7a5f7f7bf&share_source=WEIXIN&share_tag=s_i&spmid=united.player-video-detail.0.0&timestamp=1771777896&unique_k=as2hu3p&up_id=675505667&vd_source=4cb5d16c51bc8e4e6aa6a2e79c317041)[ ](https://www.bilibili.com/video/BV1m8FnzpEXm/?buvid=XX8B7808A4A184DD0B84A4153D87D04FBB2B5&from_spmid=tm.recommend.0.0&is_story_h5=false&mid=iFcKWeh4tnL3%2B5For4AhMA%3D%3D&plat_id=114&share_from=ugc&share_medium=android&share_plat=android&share_session_id=9935d8a0-9c44-4e6d-957d-f0b7a5f7f7bf&share_source=WEIXIN&share_tag=s_i&spmid=united.player-video-detail.0.0&timestamp=1771777896&unique_k=as2hu3p&up_id=675505667&vd_source=4cb5d16c51bc8e4e6aa6a2e79c317041)

DPO建立了从人类偏好到策略的映射，无需再训练奖励模型。考虑目标函数：


$$\max_{\pi_{\theta}} E_{x \sim \mathbb{D}, y \sim \pi_{\theta}}[r(x, y)] - \beta E_{x \sim \mathbb{D}}D_{\mathrm{KL}}[\pi_{\theta}(y|x) \| \pi_{\mathrm{ref}}(y|x)]$$


> $\beta$默认值： 0.1
> 
> 常用搜索范围： 0.01 到 0.5 之间。

该目标函数存在最优解：


$$\begin{aligned}\max_{\pi_{\theta}} & E_{x \sim \mathbb{D}, y \sim \pi_{\theta}(y|x)}[r_{\phi}(x, y)] - \beta E_{x \sim \mathbb{D}} D_{\mathrm{KL}}[\pi_{\theta}(y|x) \| \pi_{\mathrm{ref}}(y|x)] \\&= E_{x \sim \mathbb{D}}[E_{y \sim \pi(y|x)}[r(x, y)] - \beta \cdot D_{\mathrm{KL}}[\pi(y|x) \| \pi_{\mathrm{ref}}(y|x)]] \\&= E_{x \sim \mathbb{D}}\left[E_{y \sim \pi(y|x)}[r(x, y)] - \beta E_{y \sim \pi(y|x)}\left[\log \frac{\pi(y|x)}{\pi_{\mathrm{ref}}(y|x)}\right]\right] \\&= E_{x \sim \mathbb{D}} E_{y \sim \pi(y|x)}\left[r(x, y) - \beta \log \frac{\pi(y|x)}{\pi_{\mathrm{ref}}(y|x)}\right]\\&= E_{x \sim \mathbb{D}} E_{y \sim \pi(y|x)}\left[ - \beta \left( -\frac{1}{\beta}r(x, y) + \log \frac{\pi(y|x)}{\pi_{\mathrm{ref}}(y|x)}\right)\right]\\&=E_{x \sim \mathbb{D}} E_{y \sim \pi(y|x)}\left[\log\frac{\pi(y|x)}{\pi_{\mathrm{ref}}(y|x)}+\log\exp\left(-\frac{1}{\beta}r(x,y)\right)\right] \\&=E_{x \sim \mathbb{D}} E_{y \sim \pi(y|x)}\left[\log\left(\frac{\pi(y|x)}{\pi_{\mathrm{ref}}(y|x)}\cdot\exp\left(-\frac{1}{\beta}r(x,y)\right)\right)\right]\\&=E_{x \sim \mathbb{D}} E_{y \sim \pi(y|x)}\left[\log\left(\frac{\pi(y|x)}{\pi_{\mathrm{ref}}(y|x)\cdot\exp\left(\frac{1}{\beta}r(x,y)\right)}\right)\right]\end{aligned}$$


令$\tilde{q}(y|x) = \pi_{\text{ref}}(y|x) \exp\left( \frac{1}{\beta} r(x, y) \right)$， $Z(x) := \sum_{y} \pi_{\text{ref}}(y|x) \exp\left( \frac{1}{\beta} r(x, y) \right)$（不依赖于$y$，也不依赖于$\pi$），则归一化为概率值：


$$q(y|x) := \frac{1}{Z(x)} \pi_{\text{ref}}(y|x) \exp\left( \frac{1}{\beta} r(x, y) \right) = \frac{\tilde{q}(y|x)}{Z(x)}$$


$$\log \frac{\pi(y|x)}{\tilde{q}(y|x)} = \log \frac{\pi(y|x)}{Z(x)q(y|x)} = \log \frac{\pi(y|x)}{q(y|x)} - \log Z(x)$$


 优化目标实际变成了


$$\min_{\pi} D_{\text{KL}}(\pi(y|x) | q(y|x))$$


最优解就是$q(y|x)$，因此


$$\pi^{*}(y|x) = \frac{1}{Z(x)} \pi_{\text{ref}}(y|x) \exp\left( \frac{1}{\beta} r(x, y) \right)$$


因无法算出$Z(x)$，需要消除$Z(x)$


$$\begin{aligned}\log \pi^*(y|x) &= \log \left( \frac{1}{Z(x)} \pi_{\text{ref}}(y|x) \exp\left( \frac{1}{\beta} r(x, y) \right) \right) \\&= \log \frac{1}{Z(x)} + \log \pi_{\text{ref}}(y|x) + \log \exp\left( \frac{1}{\beta} r(x, y) \right) \\\log \pi^*(y|x) &= -\log Z(x) + \log \pi_{\text{ref}}(y|x) + \frac{1}{\beta} r(x, y) \\\frac{1}{\beta} r(x, y) &= \log \pi^*(y|x) - \log \pi_{\text{ref}}(y|x) + \log Z(x)\end{aligned}$$


$$\begin{aligned}\bullet\ & \frac{1}{\beta}r(x,y) = \log\frac{\pi^*(y|x)}{\pi_{\text{ref}}(y|x)} + \log Z(x) \\\bullet\ & r(x,y) = \beta\log\frac{\pi^*(y|x)}{\pi_{\text{ref}}(y|x)} + \beta \log Z(x) \\& r(x,y) \propto \log\frac{\pi^*(y|x)}{\pi_{\text{ref}}(y|x)} \\& \text{从概率反推出奖励，这是符合直觉的} \\\bullet\ & r(x, y_2) - r(x, y_1) = \beta \log\frac{\pi^*(y_2|x)}{\pi_{\text{ref}}(y_2|x)} - \beta \log\frac{\pi^*(y_1|x)}{\pi_{\text{ref}}(y_1|x)} \\\bullet\ & p^*(y_1 \succ y_2 \mid x) = \frac{\exp(r(x,y_1))}{\exp(r(x,y_1))+\exp(r(x,y_2))} \\& \frac{e^A}{e^A+e^B} = \frac{1}{1+e^{B-A}} = \sigma(A-B) \quad \sigma(t) = \frac{1}{1+e^{-t}} \\\bullet\ & p^*(y_1 \succ y_2 \mid x) = \sigma(r(x,y_1) - r(x,y_2))\end{aligned}$$


$$p^*(y_1 > y_2 \mid x) = \sigma \left( \beta \log \frac{\pi^*(y_1|x)}{\pi_{\text{ref}}(y_1|x)} - \beta \log \frac{\pi^*(y_2|x)}{\pi_{\text{ref}}(y_2|x)} \right)$$


人类偏好变成了一个只依赖于策略相对参考策略的log概率比差，把最优策略$\pi^*$换成可训练的策略$\pi_\theta$


$$p_\theta(y_w > y_l \mid x) = \sigma \left( \beta \log \frac{\pi_\theta(y_w|x)}{\pi_{\text{ref}}(y_w|x)} - \beta \log \frac{\pi_\theta(y_l|x)}{\pi_{\text{ref}}(y_l|x)} \right) \\\max_{\theta} E_{(x,y_w,y_l)\sim\mathbb{D}} \left[ \log \sigma \left( \beta \log \frac{\pi_\theta(y_w|x)}{\pi_{\text{ref}}(y_w|x)} - \beta \log \frac{\pi_\theta(y_l|x)}{\pi_{\text{ref}}(y_l|x)} \right) \right] \\\mathcal{L}_{\text{DPO}}(\theta; \pi_{\text{ref}}) = -E_{(x,y_w,y_l)\sim\mathbb{D}} \left[ \log \sigma \left( \beta \log \frac{\pi_\theta(y_w|x)}{\pi_{\text{ref}}(y_w|x)} - \beta \log \frac{\pi_\theta(y_l|x)}{\pi_{\text{ref}}(y_l|x)} \right) \right]$$


- DPO更新：


$$\begin{aligned}\bullet\ & \mathcal{L}_{DPO}(\theta) = -\log \sigma \left( \beta \log \frac{\pi_\theta(y_w|x)}{\pi_{\text{ref}}(y_w|x)} - \beta \log \frac{\pi_\theta(y_l|x)}{\pi_{\text{ref}}(y_l|x)} \right) \\& u = \hat{r}_\theta(x, y_w) - \hat{r}_\theta(x, y_l) = \beta \left( \log \frac{\pi_\theta(y_w|x)}{\pi_{\text{ref}}(y_w|x)} - \log \frac{\pi_\theta(y_l|x)}{\pi_{\text{ref}}(y_l|x)} \right) \\\bullet\ & \text{loss简化为了} \\& \mathcal{L} = -\log \sigma(u) \\\bullet\ & \mathcal{L}\text{对}\theta\text{求梯度：} \\& \text{链式法则} \\& \nabla_\theta \mathcal{L} = \frac{\partial \mathcal{L}}{\partial u} \cdot \nabla_\theta u\end{aligned}$$


$$\begin{aligned}\text{第一项: } & \frac{\partial}{\partial u}(-\log \sigma(u)) = -\frac{1}{\sigma(u)} \cdot \sigma'(u) \\& \sigma'(u) = \sigma(u)(1-\sigma(u)), \quad 1-\sigma(u) = \sigma(-u) \\& \frac{\partial}{\partial u}(-\log \sigma(u)) = -\sigma(-u) \\\text{第二项: } & \\& u = \beta [(\log \pi_\theta(y_w) - \log \pi_{\text{ref}}(y_w)) - (\log \pi_\theta(y_l) - \log \pi_{\text{ref}}(y_l))] \\& \nabla_\theta u = \beta (\nabla_\theta \log \pi_\theta(y_w|x) - \nabla_\theta \log \pi_\theta(y_l|x)) \\& \nabla_\theta \mathcal{L}_{DPO}(\pi_\theta; \pi_{\text{ref}}) \\&= -\beta E_{(x,y_w,y_l)\sim\mathbb{D}} \left[ \underbrace{\sigma(\hat{r}_\theta(x, y_l) - \hat{r}_\theta(x, y_w))}_{\text{当奖励估计错误时权重更高}} \left[ \underbrace{\nabla_\theta \log \pi(y_w \mid x)}_{\text{增加 } y_w \text{ 的似然}} - \underbrace{\nabla_\theta \log \pi(y_l \mid x)}_{\text{降低 } y_l \text{ 的似然}} \right] \right]\end{aligned}$$


训练监控量：

Reward Accuracy


$$Acc = E[\mathbf{1}(r^+ > r^-)]$$


Reward Margin


$$\text{Margin} = E[r^+ - r^-]$$


Rewards Chosen & Rewards Rejected


$$\hat{r}_\theta(x, y_w) \quad \hat{r}_\theta(x, y_l)$$


## GRPO, Group Relative Policy Optimization

参考：https://zhuanlan.zhihu.com/p/20021693569

![](/assets/nlp/LLM/Training Strategy/RL4LLM/11.png)

GRPO主要改进：去除value（critic） Model , reward 直接对单个q生成的response进行打分，归一化后，作为替代的优势函数。同时将KL散度抑制，移到了优势函数计算的外面。 KL 散度的计算也进行了改进。

$\mathcal{J}_{GRPO}(\theta) = \mathbb{E} \left[ q \sim P(Q), \{o_i\}_{i=1}^G \sim \pi_{\theta_{old}}(O|q) \right]$  

$$\frac{1}{G} \sum_{i=1}^{G} \left( \min \left( \frac{\pi_\theta(o_i|q)}{\pi_{\theta_{old}}(o_i|q)} A_i, \text{clip} \left( \frac{\pi_\theta(o_i|q)}{\pi_{\theta_{old}}(o_i|q)}, 1-\epsilon, 1+\epsilon \right) A_i \right) - \beta \mathbb{D}_{KL} \left( \pi_\theta \| \pi_{ref} \right) \right),$$


$$\mathbb{D}_{KL} \left( \pi_\theta \| \pi_{ref} \right) = \frac{\pi_{ref}(o_i|q)}{\pi_\theta(o_i|q)} - \log \frac{\pi_{ref}(o_i|q)}{\pi_\theta(o_i|q)} - 1,$$


where $\epsilon$ and $\beta$ are hyper-parameters; and $A_i$ is the advantage, computed using a group of rewards $\{r_1, r_2, \ldots, r_G\}$ corresponding to the outputs within each group:


$$A_i = \frac{r_i - \text{mean}(\{r_1, r_2, \cdots, r_G\})}{\text{std}(\{r_1, r_2, \cdots, r_G\})}.$$


不同于PPO有critic model预测状态价值，Adavantage计算的是组内的优势，由于去掉了专门用来纠偏的 Critic 节点，GRPO 的策略更新对奖励信号更加敏感。在这种情况下，**KL 散度作为一种“软性惩罚”**，比 Clip 这种“硬性截断”更能平滑地抑制策略的剧烈波动，防止模型在复杂推理（如 CoT）中因为某个动作概率的微调而导致整体逻辑崩溃。

GRPO的计算流程包括：

1. 采样一组输出$\{o_1,o_2,...,o_G\}$并计算每个输出的奖励$r_i$。
2. 对组内奖励进行归一化处理。
3. 使用归一化后的奖励计算优势函数$A_i$。
4. 通过最大化目标函数更新策略模型。
5. 迭代训练，逐步优化策略模型。

GRPO存在问题：

1. token级单次重要性采样偏置：重要性采样需要从参考 policy 中抽取足够多的样本，<strong>通过多样本平均来降低估计的方差，从而更稳定地估计目标分布下的期望。</strong>这里的“足够多样本”是指从行为分布进行多次独立同分布采样。在满足支持集覆盖且权重方差有限的条件下，只有当样本量$N \to \infty$时，用重要性权重加权的样本均值才能收敛到真正的目标期望。

   > 重要性采样是一个大数定律级别的工具，它需要多次采样的平均来发挥作用。单次采样的重要性权重。在统计上没有意义。


1. 优势函数依赖采样分布：采样的回答只会进行组内优势计算，没有 Critic，当采样的回答都是错误的时候，模型会学到没那么差的错误回答
2. 奖励劫持（Reward Hacking）：由于奖励模型（RM）或规则（Rule-based Reward）只是人类真实意图的**不完美代理**，模型会通过剥削这些代理的漏洞来刷分。
3. 退化性收敛（Degenerate Convergence）：如果某一次采样中，有一个样本运气好拿了高分，模型会迅速塌缩到这个样本附近。因为没有 Critic 来告诉它还有更好的路，模型会以为这已经是终点，从而丧失了探索其他更好答案的能力。

## DAPO, Decoupled Clip and Dynamic Ampling Policy Optimizaiton

[ref] [从GRPO到DAPO和GSPO：是什么、为什么以及如何实现](https://hugging-face.cn/blog/NormalUhr/grpo-to-dapo-and-gspo)


$$\small\mathcal{J}_{DAPO}(\theta) = \mathbb{E}_{(q,a) \sim P(Q), \{o_i\}_{i=1}^G \sim \pi_{\theta_{\text{old}}}(O|q)} \left[ \frac{1}{\sum_{i=1}^G |o_i|} \sum_{i=1}^G \sum_{t=1}^{|o_i|} \min \left( r_{i,t}(\theta) A_i, \text{clip} \left( r_{i,t}(\theta), 1 - \varepsilon_{\text{low}}, 1 + \varepsilon_{\text{high}} \right) A_i \right) \right] \\\text{s.t., } 0 &lt; |\{o_i | \text{is\_equivalent}(a, o_i)\}| &lt; G$$


### Clip-Higher

择一个小的$\epsilon$作为裁剪上限会导致以下问题：如果旧策略对采样到的token分配了非常低的概率，但其优势是正的（意味着旧模型采样到了非常好的东西），则当前策略几乎没有机会增加其概率，即使增加概率正是我们想要的。

> 例如，如果旧策略的概率为$0.9$，且$ϵ=0.2$，上限为$0.9×1.2=1.08$，这已经超过了最大概率$1.0$，因此永远不会被裁剪。但如果旧策略的概率为$0.2$，上限变为$0.24$。在这种情况下，即使当前策略将概率提高到$0.4$（一个很好的改进），过小的$ϵ$也会导致它被裁剪，从而有效地丢弃该token。这就是DAPO采用Clip-Higher的原因，提高上限可以提高token效率。

这本质上就是我们所说的“马太效应”。如果旧策略勉强以非常低的概率采样到一个关键token，例如“Wait”，但当前模型显著增加了该概率，它仍然可能被裁剪掉，剥夺了模型“翻盘”的机会。

Clip-Higher解决了“好token被过早限制”的问题，但它没有解决另一个常见的浪费来源：采样多样性不足。为了解决这个问题，DAPO引入了动态采样。

### 动态采样

假设对于给定的查询，我们采样了10个响应，这10个响应都非常好或非常差，始终获得最高奖励或零奖励。由于GRPO的计算方法，所有10个样本的优势都将为零，因此贡献的梯度也为零。这意味着有效贡献梯度的样本数量远低于名义样本数量，这导致高方差、不稳定的训练和样本浪费。**这种效应在训练开始时（模型较差时）和后期（模型非常好，经常产生完美响应时）尤为强烈。**

DAPO强制执行了一个额外的采样规则：对于每个查询，采样的响应集不能全部获得0或1的奖励。如果所有样本都是0或所有都是1，则会抽取额外的样本，直到违反此条件。这在约束中表示为


$$\text{s.t., } 0 &lt; |\{o_i | \text{is\_equivalent}(a, o_i)\}| &lt; G$$


### Token级别梯度消失

在GRPO中，每个token的梯度权重会随着采样响应长度的增加而减少，

> 假设我们采样了两次：一个响应有200个token，另一个有10个token。在GRPO的公式中，我们首先在每个样本内平均梯度，然后对批次进行平均。这使得第一个响应中的每个token获得$(1/200)×(1/2)$的权重，而第二个响应中的每个token获得$(1/10)×(1/2)$的权重。因此，较短响应的token影响更大。

对于较难的问题，长响应很常见。**如果这些响应质量很高，它们有价值的梯度信号就会被稀释。如果它们质量很差，仅仅因为重复或冗长，那么纠正信号也会减弱。**

DAPO的解决方案是：在计算梯度时，对所有样本中生成的token总数进行平均。在我们的例子中，长响应和短响应都给每个token分配$1/(200+10)$的权重。这平等地对待所有token，提高了处理长样本训练的效率。

这对应于将损失聚合从GRPO的


$$\frac{1}{G} \sum_{i=1}^{G} \frac{1}{|o_i|} \sum_{t=1}^{|o_i|}$$


改为DAPO的


$$\frac{1}{\sum_{i=1}^{G} |o_i|} \sum_{i=1}^{G} \sum_{t=1}^{|o_i|}$$


从经验来看，token级损失能够带来更稳定的训练，防止熵过高（导致策略随机行动），并避免熵过低时探索崩溃（Clip-Higher也有助于解决这个问题）。通过从样本级损失转向token级损失，DAPO确保了长响应对最终梯度做出相应贡献：每个token直接影响整体梯度，而与样本长度无关。

### 过长奖励整形

一旦生成的序列超过预定义的第一个长度阈值，就会对token进行惩罚，惩罚会随着长度的增长线性增加。如果长度超过第二个阈值，惩罚（通常作用于reward）会大到足以抵消正确答案的原始奖励，有效地模拟了过长响应被视为无效的场景。

## GSPO, Group Sequence Policy Optimization


*<strong>如果奖励是序列级别的，那么重要性比率也应该是序列级别的。</strong>*


![](/assets/nlp/LLM/Training Strategy/RL4LLM/12.png)

- GRPO（token 级） 更关注每个 token 的精细优化，适合需要精准控制生成细节的任务（如机器翻译、代码生成），但可能受异常 token 影响较大。
- GSPO（sequence 级） 通过句子级平均平滑了 token 级波动，训练更稳定，适合以句子整体质量为导向的任务（如摘要生成、问答），但牺牲了部分 token 级优化精度。

```Python
# GRPO
log_ratio = per_token_logps - old_per_token_logps  # 每个token的log概率差
log_importance_weights = log_ratio  # 保留token级粒度
coef_1 = torch.exp(log_importance_weights)  # 每个token的概率比

# GSPO
log_ratio = per_token_logps - old_per_token_logps  # 每个token的log概率差
# 按句子平均：总log概率差 / 有效token数（避免padding影响）
log_importance_weights = (log_ratio * completion_mask).sum(-1) / completion_mask.sum(-1).clamp(min=1.0)
log_importance_weights = log_importance_weights.unsqueeze(-1)  # 扩展为(batch_size, 1)
coef_1 = torch.exp(log_importance_weights)  # 整个句子的平均概率比
```


$$\mathcal{J}_{\text{GSPO}}(\theta) = \mathbb{E}_{x \sim \mathcal{D}, \{y_i\}_{i=1}^G \sim \pi_{\theta_{\text{old}}}(\cdot|x)} \left[ \frac{1}{G} \sum_{i=1}^G \min \left( s_i(\theta) \hat{A}_i, \text{clip} \left( s_i(\theta), 1 - \epsilon, 1 + \epsilon \right) \hat{A}_i \right) \right],$$


$$\hat{A}_i = \frac{r(x, y_i) - \text{mean}(\{r(x, y_i)\}_{i=1}^G)}{\text{std}(\{r(x, y_i)\}_{i=1}^G)},$$


$$s_i(\theta) = \left( \frac{\pi_{\theta}(y_i|x)}{\pi_{\theta_{\text{old}}}(y_i|x)} \right)^{\frac{1}{|y_i|}} = \exp \left( \frac{1}{|y_i|} \sum_{t=1} \log \frac{\pi_{\theta}(y_{i,t}|x, y_{i,&lt;t})}{\pi_{\theta_{\text{old}}}(y_{i,t}|x, y_{i,&lt;t})} \right)$$


- 该比率不再与步长索引 $t$绑定。其思想是放弃 token 级别目标，转而采用序列级别缩放。这自然引出了 GSPO 的新优化目标：用序列级重要性比率替换 token 级重要性比率。
- 序列级比率是长度归一化的，以减少方差并保持数值在一致的范围内。如果没有归一化，不同长度的答案会使比率对长度高度敏感。由于同一序列中的所有 token 共享相同的重要性比率，因此剪裁（如果触发）将剪裁整个序列，而不仅仅是某些 token。归一化因子$\frac{1}{∣o_i∣}$还可以防止长序列中少数不稳定的 token 导致比率爆炸。


1. **重要采样比在GRPO中的作用**

重要性采样允许我们在目标分布下估计期望，而我们只有来自行为分布的样本。我们通过根据目标策略和行为策略之间的概率比来对样本进行加权来实现这一点。然而，这种校正假设存在多个样本，如果只有一个样本，它无法有效地调整分布偏移。

大型模型训练中的问题是，重要性采样是逐token进行的，单个token的比率不能有效地进行分布校正。相反，它引入了高方差噪声，尤其是在不稳定的MoE设置中。这表明GRPO的token级计算可能本质上不是最优的。

另一个不匹配：我们的奖励是针对整个响应（序列级别）给出的，但在token级重要性采样中，我们将此奖励均匀地分配给token（奖励整形）并尝试单独调整它们。这在奖励信号和优化目标之间造成了粒度不匹配。


1. **GRPO在MoE架构中难以收敛**

专家激活波动性：新旧策略可能会激活不同的专家，引入结构性偏差和噪声。当$\pi_{\theta}$更新时，路由器也可能发生变化，因此即使只经过一步训练，两个策略也可能激活完全不同的专家集。这导致输出概率出现大幅波动，异常频繁地触发裁剪。被裁剪的token不贡献梯度，而剩余的token通常包含噪声。

理论上，重要性采样比应该反映在相同结构下参数更新引起的概率变化。但是专家变化会导致与优化方向无关的不可预测的高方差波动。这种方差会扭曲策略梯度估计，使训练不稳定，甚至导致崩溃。


1. **理论梯度分析：GSPO 对比 GRPO**

从目标定义来看，关键区别在于梯度计算中重要性比率的定义和使用方式。

在没有剪裁的情况下，区别在于是否对同一响应中的 token 进行不同的加权。GRPO 根据 $r_{i,t}(\theta)$ 为每个 token 分配自己的权重，而 GSPO 对序列中的所有 token 应用相同的 $s_i(\theta)$。

- **GSPO的梯度**


$$\nabla_{\theta} J_{\text{GSPO}}(\theta) = \mathbb{E} \left[ \frac{1}{G} \sum_{i=1}^{G} s_i(\theta) A_i \cdot \frac{1}{|o_i|} \sum_{t=1}^{|o_i|} \nabla_{\theta} \log \pi_{\theta}(o_{i,t} \mid q, o_{i,&lt;t}) \right]$$


这里，响应中的所有 token 共享相同的权重 $s_i(\theta)A_i/|o_i|$，确保序列内梯度的一致性。

- **GRPO的梯度**


$$\nabla_{\theta} J_{\text{GRPO}}(\theta) = \mathbb{E} \left[ \frac{1}{G} \sum_{i=1}^{G} \frac{\hat{A}_i}{|o_i|} \sum_{t=1}^{|o_i|} r_{i,t}(\theta) \nabla_{\theta} \log \pi_{\theta}(o_{i,t} \mid q, o_{i,&lt;t}) \right]$$


其中，权重 $r_{i,t}(\theta)A_i/|o_i|$ 因词元位置和上下文而异，导致方差较高，尤其是在长序列或MoE模型中。

另一个不同之处是裁剪如何与这些比率交互。对于正优势样本，GRPO 的比率范围大致为$[0, 1.x]$；对于负优势样本，其范围可以是 $[0.x, \infty)$，这是一个更宽的范围。在长序列中，这种不对称性产生的噪声会累积，导致 GRPO 下 MoE 的不稳定。

奖励指标在检测模型漂移方面也存在滞后性，等到问题出现时，模型可能已经偏离一段时间了。实验表明，GSPO 以更少的有效词元进行训练（由于更激进的裁剪），但实现了更高的训练效率。

### GSPO-token


## SAPO, Soft Adaptive Policy Optimization
