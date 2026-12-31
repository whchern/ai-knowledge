---
title: "Diffusion Policy"
order: 0
updated: 2026-05-21
---

## [Diffusion Policy](https://arxiv.org/pdf/2303.04137v4)

![](/assets/embodied-ai/模仿学习/Diffusion Policy/01.png)

a) 具有不同类型动作表示的显式策略(Explicit policy with different types of action representations)

b) 隐式策略学习以动作和观察为条件的能量函数，并优化能够最小化能量景观的动作

c)通过“条件去噪扩散过程在机器人行动空间上生成行为”，即该扩散策略不是直接输出动作，而是根据视觉观察推断且经过K次去噪迭代的动作得分梯度


扩散模型的特性
1. 表达多模态动作分布通过学习动作评分函数的梯度（Song和Ermon，2019），并在此梯度场上执行随机朗之万动力学采样，**扩散策略可以表达任意可归一化的分布**（Neal等，2011），其中包括多模态动作分布。
2. 高位输出空间扩散模型在高维输出空间中表现出了极好的可扩展性。这一特性使得策略能够联合推断一系列未来动作，而不是单步动作，这对于鼓励时间上的动作一致性和避免比较短浅的规划至关重要。
3. 稳定训练


Diffusion Policy是一种新型机器人行为生成方法（Robot Action Generation），将机器人的视觉动作策略（Visuomotor Policy）表示为条件去噪扩散过程（Conditional Denoising Diffusion Process）。

### Diffusion

&lt;p>更多详细查看&gt;&gt;&gt;[Diffusion Model](/aigc/Diffusion Model)&lt;/p>

1. **去噪扩散过程的基本公式**$x_{k-1} = \alpha (x_k - \gamma \epsilon_\theta(x_k, k) + \mathcal{N}(0, \sigma^2 I))$含义：这个公式描述了扩散过程中的一个去噪步骤。在扩散模型中，初始样本 $x_K$ 从高斯噪声中抽取，并通过一系列迭代逐步去噪，最终得到$x_0$。其中，$x_k$ 是第 $k$ 步的状态（带有噪声的样本），通过去噪过程得到 $x_{k-1}$。参数解释：

   - $\alpha$: 去噪步长的缩放系数，影响每次迭代的收敛速度。
   - $\gamma$: 学习率，控制每次更新的幅度。
   - $\epsilon_\theta(x_k, k)$: 噪声预测网络，参数为$\theta$，用于预测当前噪声的幅度。
   - $\mathcal{N}(0, \sigma^2 I)$: 高斯噪声，用于在每一步去噪时引入随机扰动，保持生成样本的多样性。以上也可被理解为是一个噪声梯度下降步长$x' = x - \gamma \nabla E(x)$，其中$E(x)$为能量函数。
   
     ```Python
     def apply_denoising_step(x_k, k, alpha, gamma, epsilon_theta, sigma):
         noise_pred = epsilon_theta(x_k, k)      # 计算噪声预测
         x_k_minus_1 = alpha * (x_k - gamma * noise_pred) + np.random.normal(0, sigma)
         return x_k_minus_1
     ```
   
     ```Python
     def gradient_descent_step(x, gamma, energy_grad):
         x_prime = x - gamma * energy_grad
         return x_prime
     ```
2. **训练过程**训练过程首先从数据集中随机抽取未修改的样本$x_0$开始，对于每个样本，随机选择一个去噪迭代$k$，然后为迭代$k$采样一个具有适当方差的随机噪声$\varepsilon_k$，然后要求<strong>噪声估计网络从添加噪声的数据样本中预测噪声：</strong>$L = MSE(\varepsilon_k, \epsilon_{\theta}(x_0+\varepsilon_k, k))$

### DDPM运动策略适配

1. **两大适配**：

   1. 动作输出
   2. 观测输入
2. <strong>闭环动作序列预测(Closed-loop action-sequence prediction)</strong>有效的动作制定应该鼓励在长期规划中的时间一致性和平滑性，同时允许对意外观察做出迅速反应。在重新规划之前，采用扩散模型生成**固定持续时间**的动序列预测：在时间步骤$t$，策略将最新的$T_o$个观测数据$O_t$作为输入，预测$T_p$个动作，其中$T_a$个动作在不重新规划的情况下在机器人上执行。

   ![](/assets/embodied-ai/模仿学习/Diffusion Policy/02.png)

   > a) 一般情况下，在时间步长$t$时，将最新$T_o$步观测数据$O_t$作为输入，并输出$T_a$步动作$A_t$;
   > 
   > b) 在基于CNN扩散策略中，对观测$O_t$应用FiLM *(Feature-wise Linear Modulation)* 调节卷积层通道
   > 
   > c）在基于Transformer的扩散策略中，观测$O_t$的嵌入被传递导每个Transformer解码器块的多头交叉注意力层每个动作嵌入使用所示注意力掩码进行约束，使其仅关注自身和之前的动作嵌入(*因果注意力）*
3. <strong>视觉观测条件化（Visual observation conditioning）</strong>使用DDPM近似条件分布：$p(A_t|O_t)$，通过DDPM去生成特定观察下的动作图像。$\bm{A}_t^{k-1} = \alpha \left( \bm{A}_t^k - \gamma \epsilon_\theta(\bm{O}_t, \bm{A}_t^k, k) \right) + \mathcal{N}(0, \sigma^2 \bm{I})$$L = MSE(\varepsilon^k, \epsilon_\theta(\bm{O}_t, \bm{A}_t^k, k))$

   ```Python
   def apply_conditional_denoising_step(A_k, O_t, k, alpha, gamma, epsilon_theta, sigma):
       noise_pred = epsilon_theta(O_t, A_k, k)
       A_k_minus_1 = alpha * (A_k - gamma * noise_pred) + np.random.normal(0, sigma)
       return A_k_minus_1
   
   def conditional_denoising_loss(pred_noise, true_noise):
       loss = np.mean((pred_noise - true_noise) ** 2)
       return loss
   ```

### Backbone

1. CNN-based Diffusion Policy在实践中发现，基于CNN的骨干网络在大多数任务上表现良好且无需过多超参数调优。然而，当期望的动作序列随着时间快速而急剧变化时(如velocity命令动作空间)，它的表现很差，可能是由于时间卷积的归纳偏差[temporal convolutions to prefer low frequency signals]，以更倾向低频信号所致。

   1. 仅通过特征线性调制（FiLM）将动作生成过程条件化在观察特征$O_t$上， 并进行去噪迭代$k$，来建模条件分布$p(A_t|O_t)$
   2. 仅预测动作轨迹，而非连接的观察动作轨迹
   3. 利用receding prediction horizon，删除了基于修复的**目标状态条件反射**。然而，目标条件反射仍然是可能的，与观测所用的FiLM条件反射方法相同
2. Time-series diffusion transformer

   1. 行动和噪声$\bm{A}_t^k$作为transformer解码器块的输入tokens传入，扩散迭代$k$的正弦嵌入作为第一个token，观察$O_t$通过共享的MLP转换为观测嵌入序列，然后作为输入特征传递到transformer解码器
   2. 在基于状态的实验中，大多数性能最佳的策略都是通过Transformer骨干实现的，特别是当任务复杂度和动作变化率较高时。然而，他们发现Transformer对超参数更敏感


**一般来说**
1. 建议从基于CNN的扩散策略实施开始，作为新任务的第一次尝试
2. 如果由于任务复杂性或高速率动作变化导致性能低下，那么可以使用时间序列扩散Transformer来潜在地提高性能，但代价是额外的调优


1. 视觉编码器

   1. ResNet-18<strong>(未进行预训练)</strong>，不同的相机视图使用不同的编码器，以对每个时间步内的图像独立编码，然后连接形成观察特征$O_t$
   2. 使用空间softmax池化替代掉全局平均池化，以维护空间信息
   3. 采用GroupNorm代替BatchNorm来实现稳定训练，这个修改对于把归一化层与指数移动平均一起使用时(通常应用于DDPM)很有必要

### 参考

https://blog.csdn.net/v_JULY_v/article/details/143651718

## [Diffusion Transformer](https://arxiv.org/pdf/2212.09748)(DiT)

![](/assets/embodied-ai/模仿学习/Diffusion Policy/03.png)

1. Patchify

输入图像$I\times I \times C$被划分为$(I/p)^2$个size为$p$的patch，再经过线性层，得到$T$个维度为$d$的视觉token，DiT使用不可学习的sin-cos位置编码表达token空间信息

1. conditioning

   1. In-Context Conditioning：将两个 embedding 作为两个 special tokens 拼接到图像块 token 后，类似 ViT 中的 cls token，实现起来比较简单，基本没有额外的计算量。
   2. Cross-Attention：将两个 embedding 拼接起来，然后在 transformer block 中插入一个 cross attention，将 embedding 作为 cross attention的 K 和 V；这也是，该方法需要引入的额外计算量最大，约增加 15%。
   3. Adaptive Layer Norm (adaLN)：$y = \gamma(c) \cdot \frac{x - \mu}{\sigma} + \beta(c)$adaLN 在 GAN 这类生成模型中的应用非常广泛。将常规的 LN 替换为 adaLN，回归 scale 和 shift 两个参数，这种方式也基本不增加计算量。
   4. adaLN-Zero：即采用零初始化，将 adaLN 的线性层参数初始化为零，网络初始化时 transformer block 的残差模块就是一个 identity 函数。除了回归scale 和 shift，**还在每个残差模块结束之前回归一个 scale**。

---

## 参考

1. `https://blog.csdn.net/jarodyv/article/details/138370566`
2. `https://zhuanlan.zhihu.com/p/683808090`
3. `https://zhuanlan.zhihu.com/p/6853326128`
4. [深入浅出【Diffusion Model】之DiT—Diffusion Transformer](https://zhuanlan.zhihu.com/p/1945531812815275721)
