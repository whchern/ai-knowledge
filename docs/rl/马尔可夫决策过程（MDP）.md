---
title: "马尔可夫决策过程（MDP）"
order: 3
updated: 2026-10-14
---

**思想：把「智能体与环境如何交互」抽象成一个五元组，使"最大化长期回报"成为一个可求解的数学问题。**


不管是让四足机器人学会行走，还是让机械臂完成抓取，上算法之前都得先做一件事：说清楚**状态是什么、动作是什么、什么时候给奖励**。这一步叫**建模（Modeling）**。

> 强化学习的算法本身是通用的——动态规划、蒙特卡洛、时序差分、PPO、SAC，本质上都是同一个 Bellman 方程的不同解法。但把具体任务写成 $(S,A,P,R,\gamma)$ 这件事，只能针对每个任务单独做。换一个任务，算法可以一行不改，而 $S,A,R$ 必须重新设计。这也是具身智能里 **reward shaping** 往往比挑算法更耗时的原因。

## 五元组定义

一个<strong>马尔可夫决策过程（Markov Decision Process, MDP）</strong>由五元组 $(S,A,P,R,\gamma)$ 完全确定：

<strong>状态空间（State Space）</strong>$S$：环境所有可能状态的集合。机械臂抓取任务里通常是关节角度与物体位姿拼成的向量。

<strong>动作空间（Action Space）</strong>$A$：智能体在每个状态下可选择的动作集合，可以是离散的（左转 / 右转 / 闭合夹爪），也可以是连续的（各关节的目标力矩）。

<strong>状态转移概率（Transition Probability）</strong>$P$<strong>：给定当前状态与动作，环境转移到下一状态的概率分布</strong> $P(s'|s,a)$<strong>。它描述的是环境自身的动力学，属于"环境的一部分"，智能体改变不了它</strong>。

<strong>奖励函数（Reward Function）</strong>$R$：任务目标的数学表达，回答"这个状态或这个动作有多好"。

<strong>折扣因子（Discount Factor）</strong>$\gamma$：取值 $[0,1]$，用来权衡眼前奖励与未来奖励。

## 智能体与环境的交互

在每个离散时步 $t$，智能体观测到状态 $s_t$，据此选择动作 $a_t$；环境给出奖励 $r_t$ 并转移到新状态 $s_{t+1}$。循环往复形成一条**轨迹（Trajectory）**：


$$s_0,a_0,r_0,s_1,a_1,r_1,\cdots,s_t,a_t,r_t,\cdots$$


从初始状态走到终止状态称为一个**回合（Episode）**，通常在有限时步 $T$ 后结束。

## 马尔可夫性质

MDP 的核心假设是：**未来只取决于当下，与如何走到当下无关**，即


$$P(s_{t+1}|s_t,a_t,s_{t-1},a_{t-1},\cdots,s_0,a_0)=P(s_{t+1}|s_t,a_t)$$


有了这条性质，状态 $s_t$ 就完整地概括了全部历史，智能体只看 $s_t$ 即可做出最优决策。

> 真实机器人场景里这条假设经常不成立。例如导航时单帧激光雷达存在遮挡，当前观测并不足以描述环境的真实状态。这时对应的过程是**部分可观测马尔可夫决策过程（Partially Observable MDP, POMDP）**，常用的补救办法是把历史帧叠加进状态表示——<strong>帧堆叠（Frame Stacking）</strong>或观测历史窗口。本质上是"人为扩充状态"，用更多的历史信息把 POMDP 近似回 MDP。

## 状态转移矩阵

状态空间有限时，转移关系可以写成一个矩阵：


$$P_{ss'}=\begin{pmatrix}p_{11}&p_{12}&\cdots&p_{1n}\\p_{21}&p_{22}&\cdots&p_{2n}\\\vdots&\vdots&\ddots&\vdots\\p_{n1}&p_{n2}&\cdots&p_{nn}\end{pmatrix}$$


其中 $n$ 为状态数，$p_{ij}$ 表示从状态 $i$ 转移到状态 $j$ 的概率，且**从同一状态出发转移到各状态的概率之和为 1**。

## 回报与折扣因子

智能体的目标是最大化累积奖励，这个累积量称为**回报（Return）**：


$$G_t=R_{t+1}+\gamma R_{t+2}+\gamma^2R_{t+3}+\cdots=\sum_{k=0}^{\infty}\gamma^kR_{t+k+1}$$


它的递归形式几乎是所有 RL 算法推导的起点：


$$G_t=r_{t+1}+\gamma G_{t+1}$$


### 折扣因子的作用

$\gamma$ 接近 0 时，智能体只看眼前，行为近乎贪心；$\gamma$ 接近 1 时，智能体重视远期回报，愿意牺牲即时收益换取长期收益。机器人行走这类以稳定性为目标的任务，通常需要较大的 $\gamma$。

### 有效视界

$\gamma$ 也可以反过来读成"智能体到底能看多远"，这个量称为**有效视界（Effective Horizon）**：


$$H_{\mathrm{eff}}=\frac{1}{1-\gamma}$$


#### 等效折扣时间尺度

$H_{\mathrm{eff}}$ 不是取 $\log$ 算出来的，而是无穷等比数列求和的结果。假设每一步奖励恒为 1，回报就退化成一个等比数列：


$$G_t=1+\gamma+\gamma^2+\gamma^3+\cdots=\frac{1}{1-\gamma}$$


当 $\gamma=0.99$ 时 $G_t=100$。**这里的 100 不意味着模型只关注未来 100 步**，它表示的是：无限未来的折扣权重之和，相当于 100 个权重为 1 的时间步。

它还有一层更直观的含义：走满 $H_{\mathrm{eff}}$ 步后，单步奖励的权重恰好衰减到约 $\frac{1}{e}\approx0.368$。例如 $\gamma=0.9$ 时 $0.9^{10}\approx0.349$，$\gamma=0.99$ 时 $0.99^{100}\approx0.366$，$\gamma=0.999$ 时 $0.999^{1000}\approx0.368$，且 $\gamma\to1$ 时 $\gamma^{1/(1-\gamma)}\to e^{-1}$ 严格成立。也就是说，$H_{\mathrm{eff}}$ 就是"折扣衰减到约三分之一"的那一步，$\gamma$ 越大这个近似越准。

> $H_{\mathrm{eff}}$ 是**决策的前瞻步数**，不是 episode 的长度。$T$ 由环境规定，$H_{\mathrm{eff}}$ 由你通过 $\gamma$ 选择，两者独立——调 $\gamma$ 调的是智能体的"远视程度"。

#### 阈值视界

如果想知道"未来多少步之后，奖励的权重会衰减到某个阈值"，这时才需要 $\log$。第 $k$ 步的折扣权重为 $w_k=\gamma^k$，令它衰减到初始值的 $\epsilon$：


$$\gamma^H=\epsilon\quad\Longrightarrow\quad H=\frac{\ln\epsilon}{\ln\gamma}$$


以 $\gamma=0.99$ 为例：衰减到 50% 需约 69 步，到 10% 需约 229 步，到 5% 需约 298 步，到 1% 需约 458 步。所以尽管 $H_{\mathrm{eff}}=100$，未来第 458 步的奖励仍然保留约 1% 的权重——只是轻，不是没有。再往外，衰减到一般意义上"可忽略"的 1% 大约需要 $4.6\,H_{\mathrm{eff}}$ 步。

#### 覆盖率视界

更贴合直觉的定义是**累计权重覆盖率**：希望未来 $H$ 步覆盖掉全部折扣权重的 95%，即


$$\frac{\sum_{k=0}^{H-1}\gamma^k}{\sum_{k=0}^{\infty}\gamma^k}=0.95\quad\Longrightarrow\quad 1-\gamma^H=0.95\quad\Longrightarrow\quad H_{95\%}=\left\lceil\frac{\ln 0.05}{\ln\gamma}\right\rceil$$


这样定义的解释非常明确：未来多少步能覆盖 95% 的折扣权重。$\gamma=0.9$ 时为 29 步，$\gamma=0.95$ 为 59 步，$\gamma=0.99$ 为 299 步，$\gamma=0.995$ 为 598 步，$\gamma=0.999$ 为 2995 步。

#### 三种视界的关系

当 $\gamma$ 接近 1 时，$\ln\gamma\approx-(1-\gamma)$，代入阈值视界可得


$$H_\epsilon\approx\frac{-\ln\epsilon}{1-\gamma}=(-\ln\epsilon)\cdot H_{\mathrm{eff}}$$


也就是说这三种"视界"并不是三套不同的东西，而是同一个量的不同常数倍：取 $\epsilon=1/e$ 时 $-\ln\epsilon=1$，正好回落成 $H_{\mathrm{eff}}$；取 $\epsilon=0.05$ 时 $-\ln 0.05\approx3$，于是 $H_{95\%}\approx3H_{\mathrm{eff}}$——上一节那串数字与 $H_{\mathrm{eff}}$ 的比值 2.90 → 2.95 → 2.99 → 3.00，正是一路收敛到 3。

> 这个近似有适用边界：$\gamma=0.99$ 时误差约 0.5%，$\gamma=0.9$ 时已达 5%。因此小 $\gamma$ 下不宜拿它做定量换算，只能当数量级估计。

#### 理论分析中的 1/(1-γ)

既然 $H_{\mathrm{eff}}$ 不是严格意义上的视界，为什么文献仍广泛使用它？因为 $1/(1-\gamma)$ 是理论中自然出现的量，它直接出现在：**Bellman 算子的收缩性质与误差界**、**价值函数的上界**$|V^\pi(s)|\leq\frac{R_{\max}}{1-\gamma}$、**折扣占用分布（discounted occupancy measure）的归一化**、以及**样本复杂度分析**中。它不需要人为选定 90%、95% 还是 99% 的阈值，这是理论研究偏爱它的原因。

#### 机器人与 VLA 场景的注意事项

**折扣因子不等于 action horizon**。$\gamma$ 决定的是未来奖励的重要程度，不是模型该一次预测或执行多少步动作。即使 $\gamma=0.99$，也不代表模型应该一次输出 100 步动作。

**单报** $H_{\mathrm{eff}}$ **不够**。分析机器人任务的长期决策能力时，最好同时报告 $H_{95\%}$，并明确环境的时间步长——10 Hz 与 50 Hz 下同样的步数相差 5 倍。

**折扣视界不等于规划能力**。它只是奖励函数对未来的加权方式，实际能规划多远还取决于策略、训练算法与任务的奖励结构。

## 策略与价值函数

### 策略

<strong>策略（Policy）</strong>$\pi$ 是状态到动作的映射规则：


$$\pi(a|s)=P(A_t=a|S_t=s)$$


分**确定性策略**与**随机性策略**两种。具身智能里更常用随机策略，因为它自带探索能力，并且对传感器噪声、动力学误差更鲁棒。

### 状态价值与动作价值

<strong>状态价值函数（State Value Function）</strong>衡量"处在这个状态有多好"：


$$V_\pi(s)=\mathbb{E}_\pi\left[G_t\mid S_t=s\right]$$


<strong>动作价值函数（Action Value Function）</strong>衡量"在这个状态下做这个动作有多好"：


$$Q_\pi(s,a)=\mathbb{E}_\pi\left[G_t\mid s_t=s,a_t=a\right]$$


两者的关系是，状态价值等于动作价值按策略加权平均：


$$V_\pi(s)=\sum_{a\in A}\pi(a|s)Q_\pi(s,a)$$


$V$ 用来评价策略的整体优劣，而 $Q$ 是真正拿来选动作的那一支。

## 有模型与无模型

<strong>有模型（Model-Based）</strong>方法已知 $P$ 与 $R$，可以直接做规划，典型如动态规划，适用于能拿到环境模型的仿真场景。

<strong>无模型（Model-Free）</strong>方法不学环境模型，只靠交互采样来估计价值或策略，典型如 PPO、SAC。真实机器人上无模型方法占主流，正因为**真实环境的动力学几乎不可能精确建模**。

## 预测与控制

**预测（Prediction）**：给定策略，评估它有多好，也就是算出价值函数。

**控制（Control）**：找到最优策略，使累积回报最大。

复杂任务里两者必须交替推进：一边改进策略，一边评估当前策略。**Actor-Critic 框架就是这件事的直接体现**——Actor 负责控制，即更新策略；Critic 负责预测，即估计价值。


**本质：MDP 定义的是问题，不是解法。算法通用，建模定制。**


## 参考

- Datawhale《Dive into Embodied AI》— [2. 马尔可夫决策过程](https://datawhalechina.github.io/dive-into-embodied-ai/docs/foundations/rl-for-robotics/mdp)
