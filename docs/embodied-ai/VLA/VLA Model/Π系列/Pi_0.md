---
title: "Pi_0"
order: 0
updated: 2026-04-23
---

### 一、核心洞见 (Core Insights)

#### 1. 互联网知识迁移 + 流匹配动作生成

论文的核心洞见在于**结合两个原本分离的技术路线**：

- **VLM 预训练**：利用 PaliGemma 等视觉-语言模型的互联网规模语义知识，解决机器人数据稀缺问题
- **流匹配 (Flow Matching)**：用连续扩散过程替代传统的离散动作预测，实现高频、精细、多模态的动作分布建模

正如论文所述：

> "By basing our model on a VLM, we inherit the general knowledge, semantic reasoning, and problem-solving abilities of language- and vision-language models."

#### 2. 预训练/后训练分离策略

借鉴大语言模型的训练范式，采用**两阶段训练**：

- **预训练阶段**：在多样化、大规模的跨具身数据上训练（约10,000小时），学习广泛的物理交互能力
- **后训练阶段**：在少量高质量、特定任务数据上微调，获得高效、流畅的任务执行能力

论文解释这一设计的直觉：

> "Training only on high-quality data does not teach the model how to recover from mistakes... Training on only lower-quality pre-training data does not teach the model to act efficiently and robustly."

#### 3. 动作专家架构 (Action Expert)

关键设计是**混合架构**：VLM 主干处理视觉和语言，专门的"动作专家"处理机器人物理状态和高频动作。这类似于 Mixture-of-Experts，但只有两个专家：

- **VLM 专家**：处理图像 $I_t$ 和语言 $\ell_t$
- **动作专家**：处理状态 $q_t$ 和动作块 $A_t$

---

### 二、数据构建 (Data Construction)

#### 预训练数据混合 (Pre-training Mixture)

数据来自 **7种不同的机器人平台**，涵盖 **68个任务**：

| 机器人配置 | 描述 | 动作维度 |
|-|-|-|
| UR5e | 单臂 + 平行夹爪 | 7-DOF |
| Bimanual UR5e | 双臂 UR5e | 14-DOF |
| Franka | 单臂 | 8-DOF |
| Bimanual Trossen | 双臂 (ALOHA配置) | 14-DOF |
| Bimanual ARX & AgileX | 双臂 | 14-DOF |
| Mobile Trossen & ARX | 移动双臂 (非完整约束底座) | 14-DOF 配置, 16-DOF 动作 |
| Mobile Fibocom | 移动双臂 (完整约束底座) | 14-DOF 配置, 17-DOF 动作 |


#### 数据组成

- **自有数据**：903M 时间步（106M来自单臂，797M来自双臂）
- **开源数据**：包括 OXE、Bridge v2、DROID
- **控制频率**：支持高达 50 Hz 的高频控制

#### 数据加权策略

由于不同任务数据量不平衡，采用幂律加权：


$$w = n^{0.43}$$


其中 $n$ 是该任务-机器人组合的样本数，避免数据量大的任务过度主导训练。


#### 统一表示

- **零填充**：所有机器人的配置和动作向量都填充到最大维度（18维：2×6DOF手臂 + 2夹爪 + 移动底座 + 升降躯干）
- **图像掩码**：少于3个相机的机器人，缺失的图像槽位被掩码

#### 后训练数据 (Post-training)

- **简单任务**：仅需 5 小时数据
- **复杂任务**（如折衣服）：需要 100+ 小时数据
- 强调**高质量、一致的策略**，教授流畅、高效的执行方式

---


### 三、输入与输出 (Inputs and Outputs)


#### 输入格式

在每个时间步 $t$，模型接收观察 $o_t$：


$$o_t = [I^1_t, ..., I^n_t, \ell_t, q_t]$$


其中：

- **$I^i_t$**：第 $i$ 个 RGB 相机图像（每个机器人2-3个视角）
- **$\ell_t$**：语言指令的token序列（任务描述或细粒度子任务）
- **$q_t$**：机器人本体感知状态（关节角度向量）

#### 输出格式

模型输出一个**动作块**（action chunk）：


$$A_t = [a_t, a_{t+1}, ..., a_{t+H-1}]$$


- **$H = 50$**：动作块长度，即预测未来50个时间步的动作
- **$a_t$**：时间步 $t$ 的连续动作向量（维度取决于机器人，最大18维）

#### 控制频率

- **单臂机器人**（UR5e, Franka）：20 Hz
- **其他机器人**（双臂、移动机械臂）：50 Hz
- 推理频率：每0.5-0.8秒运行一次模型（执行25-16个动作后重新推理）

---


### 四、损失函数与约束 (Loss Function)


#### 条件流匹配损失

$\pi_0$ 使用**条件流匹配**（Conditional Flow Matching）来建模连续动作分布。损失函数为：


$$\mathcal{L}_\tau(\theta) = \mathbb{E}_{p(A_t|o_t), q(A_t^\tau|A_t)} \left[ \|v_\theta(A_t^\tau, o_t) - u(A_t^\tau|A_t)\|^2 \right]$$


#### 关键组件


**1. 噪声动作生成**：

- 采样随机噪声 $\epsilon \sim \mathcal{N}(0, I)$
- 计算"噪声动作"：$A_t^\tau = \tau A_t + (1-\tau)\epsilon$
- 其中 $\tau \in [0,1]$ 是流匹配时间步

**2. 去噪向量场**：


$$u(A_t^\tau|A_t) = A_t - \epsilon$$


模型学习预测向量场 \$v\_\theta(A_t^\tau, o_t)\$，使其匹配真实去噪方向。


**3. 时间步采样分布**：

论文设计了一个特殊的采样策略，从**偏移的Beta分布**采样 $\tau$：


$$p(\tau) = \text{Beta}\left(\frac{s-\tau}{s}; 1.5, 1\right)$$


- 强调较低（噪声较大）的时间步
- 设置截断值 $s = 0.999$，不采样高于此值的时间步
- 论文假设动作预测比图像合成更困难（观察信息约束更强），因此需要更多关注高噪声区域

#### 推理过程

通过积分学习到的向量场生成动作：

- 从随机噪声 $A_t^0 \sim \mathcal{N}(0, I)$ 开始
- 使用**前向欧拉积分**（10步，\$\delta = 0.1\$）：


$$A_t^{\tau+\delta} = A_t^\tau + \delta \cdot v_\theta(A_t^\tau, o_t)$$


---


### 五、模型架构 (Model Architecture)


#### 总体结构

- **VLM 主干**：PaliGemma（3B参数，基于Gemma 2B）
- **动作专家**：新增 300M 参数
- **总参数量**：3.3B

#### 关键设计细节


**1. 块级因果注意力掩码 (Blockwise Causal Attention)**：

三个注意力块，块内双向注意力，块间因果：

- **块1**：$[I^1_t, ..., I^n_t, \ell_t]$ - 图像和语言
- **块2**：$[q_t]$ - 机器人状态
- **块3**：$[a_t^\tau, ..., a_{t+H-1}^\tau]$ - 噪声动作

块1（VLM预训练输入）不能关注后面的块（最小化分布偏移）。状态块单独设置以便缓存键值对。


**2. 流匹配时间步嵌入**：

通过MLP将时间步 $\tau$ 和噪声动作一起编码：


$$\text{Emb}(a_{t'}^\tau) = W_3 \cdot \text{swish}\left(W_2 \cdot \text{concat}(W_1 \cdot a_{t'}^\tau, \phi(\tau))\right)$$


其中 $\phi(\tau)$ 是正弦位置编码。


**3. 动作专家架构**：

- 与VLM主干通过自注意力层交互
- 使用更小的配置：{width=1024, mlp_dim=4096}（对比VLM的{2048, 16384}）
- 使用多查询注意力（Multi-Query Attention）

**4. 推理优化**：

- 缓存观察 $o_t$ 的键值对
- 每步流匹配积分只需重新计算动作token的后缀

![](/assets/embodied-ai/VLA/VLA Model/Π系列/Pi_0/01.png)
