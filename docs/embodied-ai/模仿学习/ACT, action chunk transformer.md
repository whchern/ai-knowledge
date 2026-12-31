---
title: "ACT, action chunk transformer"
order: 1
updated: 2026-05-21
---

## 模型结构

![](/assets/embodied-ai/模仿学习/ACT, action chunk transformer/01.png)

Vector Quantization, VQ


## ALOHA

## 设计哲学

### Action chunk

论文在Action chunk这里最想强调的是：需要闭环修正的“有效决策次数”由$T$变为$\frac{T}{k}$ 。因此，chunking 的核心价值不是“让单次预测更简单”，而是“用更长预测换更短有效时域”。

> ACT 的 chunking 真正减少的，不是动作步数，而是“需要重新闭环决策的次数”。
> 
> 这里的“有效时域”不是物理时间长度，而是：策略需要持续稳定决策、并承担误差传播压力的决策链长度（为了完成一个完整的物理任务，模型系统必须进行“独立、依赖当前状态的闭环决策”的总次数（为了完成一个完整的物理任务，模型系统必须进行“独立、依赖当前状态的闭环决策”的总次数）。
> 
> $H_{effective}=\frac{H}{\text{chunk\_size}}$，其中H=未来需要考虑的时间步数

### CVAE

论文把第二个挑战表述为 `noisy human demonstrations`：即使由同一个操作者采集，同一观测附近仍可能对应多条合法轨迹；而且在人类认为“精度不那么关键”的区段，动作往往更随机。若直接用单峰回归，模型容易把这些差异平均成一条不可执行的“中间轨迹”。

因此，CVAE 在 ACT 里的作用，并不只是抽象地“建模多模态”，而是更具体地处理人类示教中的随机性、多解性，以及不同精度区段的变化分布。ACT 用条件变分自编码器建模该多模态性：


$$\log p_\theta(a \mid s) \geq \mathbb{E}_{q_\phi(z \mid a, s)}[\log p_\theta(a \mid s, z)] - D_{KL}(q_\phi(z \mid a, s) \| p(z))$$


$$L_{CVAE} = L_{reconst} + \beta D_{KL}(q_\phi \| \mathcal{N}(0, I))$$


结构上的关键点：

1. 编码器只在训练时使用，用当前本体感觉与目标动作序列推断$z$；为加速训练，论文实现不把图像送入编码器。
2. 解码器（策略）在训练时接收观测与$z$ ，输出$k\times 4$动作。
3. 推理时丢弃编码器，设 $z=0$（先验均值，$z$被限制符合高斯分布，均值往往对应稳定的高频模式）做确定性解码。

这里最容易误解的一点是：ACT 并不是在推理时不断采样不同风格动作再做选择。论文实际部署时直接固定$z=0$（固定一种风格动作），因此执行仍是确定性的。CVAE 的主要价值发生在训练阶段：它把示教中的随机性和多解性（不同风格动作）吸收到潜变量里，让解码器不必用单峰回归硬拟合所有人类轨迹。

### Temporal Ensembling

朴素 chunking 每  步才更新观测，容易在切换点产生不连续动作。ACT 的改进是每步都查询策略，得到多个覆盖同一时刻  的重叠预测，再加权融合。


$$a_t = \frac{\sum_i w_i A_t[i]}{\sum_i w_i}, \quad w_i = \exp(-mi)$$


$A_t[i]$表示“针对当前时刻 $t$的第 $i$个候选动作”，其中$i=0$是最早写入缓冲区的旧预测， $i$越大表示越新的预测。$w_0$对应 oldest action。

该机制的作用：

1. 不增加训练成本，仅增加推理时计算。
2. 在同一时刻融合多个估计，缓和 chunk 边界处“突然切换观测”的不连续性。
3. 不等价于“跨时刻平滑”，因为融合对象是“对同一时刻的不同预测”，而不是相邻时刻的动作。

关于超参数$m$：由于权重按$\exp(-mi)$衰减， $m$越小，衰减越慢，更新观测带来的新预测就越快参与融合；$m$越大，则执行更保守。

## 代码理解

1. Act policy 封装代码，此处ACTpolicy继承nn.Module并且重写\_\_call\_\_原因：这在强化学习/模仿学习中很常见，是一种高层策略封装。几个实际好处：

   - **用 `call` 封装训练逻辑，让 `policy(batch)` 直接返回 loss 或 action** 

   - **自动设备转移**（`.to(device)`）, `nn.Module` 会递归地把所有子模块（`self.model`）移到指定设备。不需要`policy.model.to(device)`
   - **自动参数管理，**`policy.parameters()`即可不需要`policy.model.parameters()`
   - **PyTorch 生态兼容：**
   
     - 可以被 `DistributedDataParallel` 包装（虽然不常见）
     - 可以用 `torch.jit.script`（如果改造）
     - 更容易集成到基于 `nn.Module` 的框架中

```Python
class ACTPolicy(nn.Module):
    def __init__(self, args_override):
        super().__init__()
        model, optimizer = build_ACT_model_and_optimizer(args_override)
        self.model = model # CVAE decoder
        self.optimizer = optimizer
        self.kl_weight = args_override['kl_weight']
        self.vq = args_override['vq']
        print(f'KL Weight {self.kl_weight}')

    def __call__(self, qpos, image, actions=None, is_pad=None, vq_sample=None):
        env_state = None
        normalize = transforms.Normalize(mean=[0.485, 0.456, 0.406],
                                         std=[0.229, 0.224, 0.225])
        image = normalize(image)
        if actions is not None: # training time
            actions = actions[:, :self.model.num_queries]
            is_pad = is_pad[:, :self.model.num_queries]

            loss_dict = dict()
            a_hat, is_pad_hat, (mu, logvar), probs, binaries = self.model(qpos, image, env_state, actions, is_pad, vq_sample)
            if self.vq or self.model.encoder is None:
                total_kld = [torch.tensor(0.0)]
            else:
                total_kld, dim_wise_kld, mean_kld = kl_divergence(mu, logvar)
            if self.vq:
                loss_dict['vq_discrepancy'] = F.l1_loss(probs, binaries, reduction='mean')
            all_l1 = F.l1_loss(actions, a_hat, reduction='none')
            l1 = (all_l1 * ~is_pad.unsqueeze(-1)).mean()
            loss_dict['l1'] = l1
            loss_dict['kl'] = total_kld[0]
            loss_dict['loss'] = loss_dict['l1'] + loss_dict['kl'] * self.kl_weight
            return loss_dict
        else: # inference time
            a_hat, _, (_, _), _, _ = self.model(qpos, image, env_state, vq_sample=vq_sample) # no action, sample from prior
            return a_hat
```


---

## Reference 

1. [源码复现|10分钟带你复现Mobile ALOHA SIM，超详细教程（附范文+代码）](https://zhuanlan.zhihu.com/p/678274908)
2. [Aloha 机械臂的学习记录1——AWE：Bimanual Simulation Suite（Save waypoints）](https://blog.csdn.net/qq_54900679/article/details/134890424)
