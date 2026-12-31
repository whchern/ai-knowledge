---
title: "Action Tokenization"
order: 0
updated: 2025-08-07
---

## **Binning scheme**

###  [**RT1**](https://arxiv.org/pdf/2212.06817)、[**RT2**](https://arxiv.org/pdf/2307.15818)、[**RTH**](https://arxiv.org/pdf/2403.01823)

#### **RT-1**


为了tokenize动作，**将每个动作离散化为256个动作区间**。RT-1考虑的动作维度包括七个用于手臂运动的变量（x、y、z、滚转、俯仰、偏航和夹爪开合度），三个用于基座运动的变量（x、y、偏航）以及一个离散变量，用于在三种模式间切换：控制手臂、控制基座或终止当前回合。对于每一个变量，将目标值映射到对应的区间内，从而将其转化为相应的标记。
**动作向量标记过程：**
- 离散维度(如terminate)直接作为标记；
- 连续维度(如向量和夹持器开合度)会被分桶(bucketing)离散化（256个bin）；
- 每个维度有vocab_size个桶，根据最小/最大值均匀分布。


![](/assets/embodied-ai/VLA/Action Tokenization/01.png)


```Python
if spec.dtype == tf.int32:
    # Int32 actions are already assumed to be tokens, assume it is smaller
    # than the vocab size, so all we need to do is pad zeros.
    tf.debugging.assert_equal(1, tf.reduce_sum(a, axis=-1))
    # extract the token [batch, 1]
    token = tf.argmax(a, axis=-1, output_type=tf.int32)
    tf.debugging.assert_less(token, self._vocab_size)
    # Add a seq dimension [batch, 1]
    token = tf.expand_dims(token, axis=-1)
else:
    a = tf.clip_by_value(a, spec.minimum, spec.maximum)
    # Normalize the action [batch, actions_size]
    token = (a - spec.minimum) / (spec.maximum - spec.minimum)
    # Bucket and discretize the action to vocab_size, [batch, actions_size]
    token = tf.cast(token * (self._vocab_size - 1), tf.int32)
```

#### **RT-2**

![](/assets/embodied-ai/VLA/Action Tokenization/02.png)

**Backbone:** PaLI-X, PaLM-E -> RT-2-PaLI-X, RT-2-PaLM-E

RT-2考虑6个自由度（x、y、z、滚转、俯仰、偏航）+夹爪开合度+终止命令，总共8个维度。

RT-2动作编码与RT-1类似，将连续变量离散为256个bins，将机器动作离散为8个整数。与RT-1不同，RT-2基于LLM，故需要256个LLM现有的token代表action，RT-2对不同的模型有不同的token选择：

1. **PaLI-X**

PaLI-X模型下，整数到1000都有独立的token，所以作者简单地采用0-256对应的token。

1. **PaLM-E**

改写256个使用频率最低的token。

action vector被转换为单个字符串后简单地进行拼接，并且用空格隔开。例如：`1 128 91 241 5 101 127.`

![](/assets/embodied-ai/VLA/Action Tokenization/03.png)


**VQA format**: “Q: what action should the robot take to [task instruction]? A:”
**Co-Fine-Tuning**: a key technical detail of the training recipe that improves robot performance is co-fine-tuning robotics data with the original web data instead of naïve finetuning on robot data only.
**Output Constraint**: to ensure that RT-2 outputs valid action tokens during decoding, we constrain its output vocabulary via only sampling valid action tokens when the model is prompted with a robot-action task, whereas the model is still allowed to output the full range of natural language tokens on standard vision-language tasks.


#### **RT-H**

**RT-H builds an action hierarchy using language motions.**

![](/assets/embodied-ai/VLA/Action Tokenization/04.png)

1. **language motion query** $\pi_h:\mathcal{O}\times \mathcal{G} \rightarrow \mathcal{Z}$

2. **action query** $\pi_l: \mathcal{O}\times\mathcal{G} \times \mathcal{Z} \rightarrow \mathcal{A}$


$$\pi(a,z|o,g)=\pi_h(z|o,g)\pi_l(a|o,g,z)$$


使用单个VLM（based on RT-2）处理两个query。**action处理与RT-2一致**。

#### [**Openvla**](https://arxiv.org/pdf/2406.09246)

![](/assets/embodied-ai/VLA/Action Tokenization/05.png)

**backbone:** Llama2 7B

openvla预测7维机器控制动作（x、y、z、滚转、俯仰、偏航）+夹爪开合度

通用采用类似RT-1的方式，将每一个动作维度离散为256个bins，对每一个动作维度，设置bin的宽度为训练动作数据第1到第99分位数的均匀划分，**使用分位数而不是min-max边界使得模型可以忽略数据中的离群值。**（这些离群值可能会扩大离散区间以及降低动作离散化的有效粒度）因为Llama2只保留了100个特殊token用于微调，因此同样改写256个使用频率最低的token作为动作token。

- language motion的程序化生成方法对于七个自由度的机器人，`pos x y z, rot x y z, close/open gripper`，每个自由度可以绑定两个与空间方向相关的语言描述，比如x增大对应到move arm forward/backward，旋转可以对应到向左向右转。这样得到若干基本的language motion。一个language motion可能对应多个不同运动幅度的action。

之后按照运动幅度的大小，对language motion进行两两组合，比如主要往前移动但是爪子慢慢合上，可以组合成一个新的lang motion: move arm forward and close gripper。

### **Language sub-tasks**

####  [**Interactive Language**](https://arxiv.org/pdf/2210.06407)


![](/assets/embodied-ai/VLA/Action Tokenization/06.png)


![](/assets/embodied-ai/VLA/Action Tokenization/07.png)


直接训练条件策略$\pi_{\theta}(a|s, l)$，从图像帧$s$和language instrution$l$映射到动作$a$。

#### [**Palm-e**](https://arxiv.org/pdf/2303.03378)

![](/assets/embodied-ai/VLA/Action Tokenization/08.png)

模型只输出语言：

1. 具身问答/场景描述任务：直接输出语言结果；
2. 具身planing/控制任务：生成限制的low-level命令。

实际应用底层policy采用**Interactive language: Talking to robots in real time**工作将low-level command转换为low-level robot actions

#### **Do as i can and not as i say: Grounding language in robotic affordances**

### **Keypoints**

#### [**Pivot**](https://arxiv.org/pdf/2402.07872)


![](/assets/embodied-ai/VLA/Action Tokenization/09.png)


![](/assets/embodied-ai/VLA/Action Tokenization/10.png)


1. 视觉提示映射$\Omega(I, a_{1:M})=(\hat{I}, w_{1:M})$: 将观测得到的图像$I$与一组候选动作$a_{1:M}$转换为带注释的图像信息$\hat{I}$和文本标签$w_{1:M}$ 。
2. 对于视觉提示映射$\Omega$，将动作表示为从机器人发出的箭头，如果看不到机器人，则表示图像中心。对于三维问题，箭头的颜色和标签的大小表示前进和后退。Pivot在这些动作的末尾圈出一个数字标签来使得VLMs进行选择。

#### [**Rekep**](https://arxiv.org/pdf/2409.01652)

ReKep的一个实例是一个函数$f:\mathbb{R}^{K\times 3}\rightarrow \mathbb{R}$，它将关键点数组（记作$k$）映射到一个无界的成本，其中$f(\boldsymbol{k}) \leq 0$表示约束已满足。

![](/assets/embodied-ai/VLA/Action Tokenization/11.png)

- 函数$f$实现为一个无状态的 Python 函数，包含对关键点进行的 NumPy 操作，这些操作可能是非线性和非凸的；
- 本质上，ReKep 的一个实例编码了关键点之间的一种期望的空间关系，这些关键点可能属于机器人手臂、物体部件和其他代理；
- 然而，一个操作任务通常涉及多个空间关系，并且可能具有多个时间上相互依赖的阶段，每个阶段都包含不同的空间关系。

- 将任务分解为$N$个阶段，并使用ReKep为每个阶段$i \in\{1, \ldots, N\}$指定两种约束其中，$f_{\text {sub-goal }}^{(i)}$编码了在阶段$i$结束时要实现的一个关键点关系，相当于是阶段目标其中，$f_{\text {path }}^{(i)}$编码了在阶段$i$内每个状态都要满足的一个关键点关系，相当于是规划路径


$$\mathcal{C}_{\text {sub-goal }}^{(i)}=\left\{f_{\text {sub-goal }, 1}^{(i)}(\boldsymbol{k}), \ldots, f_{\text {sub-goal }, n}^{(i)}(\boldsymbol{k})\right\}$$

  1. 一组子目标约束

  1. 一组路径约束$\mathcal{C}_{\text {path }}^{(i)}=\left\{f_{\text {path }, 1}^{(i)}(\boldsymbol{k}), \ldots, f_{\text {path }, m}^{(i)}(\boldsymbol{k})\right\}$
- 如上图倒水任务，它包括三个阶段：抓取、对齐和倒水

  1. 阶段1的子目标约束(sub-goal constraint)，将末端执行器拉向茶壶把手；
  2. 阶段2的子目标约束指定茶壶嘴需要在杯口上方，此外，阶段2的路径约束(path constraint)，确保茶壶保持直立，以避免在运输过程中洒出；
  3. 阶段3的子目标约束指定了理想的倒水角度。


将末端执行器姿态表示为$\mathbf{e} \in S E(3)$，为了执行操作任务，旨在通过如下公式化控制问题来获得整体离散时间轨迹$\mathbf{e}_{1: T}$


$$\underset{\mathbf{e}_{1: T}, g_{1: N}}{\arg \min } \sum_{i=1}^{N}\left[\lambda_{\text {sub-goal }}^{(i)}\left(\mathbf{e}_{g_{i}}\right)+\sum_{t=g_{i-1}}^{g_{i}} \lambda_{\text {path }}^{(i)}\left(\mathbf{e}_{t}\right)\right] \quad\text{s.t.} \left\{\begin{array}{l} \mathbf{e}_{1}=\mathbf{e}_{\text {init }}, g_{0}=1,0&lt;g_{i}&lt;g_{i+1} \\ f\left(\boldsymbol{k}_{g_{i}}\right) \leq 0, \forall f \in \mathcal{C}_{\text {sub-goal }}^{(i)} \\ f\left(\boldsymbol{k}_{t}\right) \leq 0, \forall f \in \mathcal{C}_{\text {path }}^{(i)}, t=g_{i-1}, \ldots, g_{i} \\ \boldsymbol{k}_{t+1}=h\left(\boldsymbol{k}_{t}, \mathbf{e}_{t}\right), t=1, \ldots, T-1 \end{array}\right. \text{(1)}$$


其中，$e_t$表示在时间$t$的末端执行器姿态，$g_{i} \in\{1, \ldots, T\}$是从阶段$i$到阶段$i+ 1$的转换时间，$k_t$是时间$t$的关键点位置数组，$h$是关键点的前向模型，$\lambda_{\text {sub-goal }}^{(i)}$和$\lambda_{\text {path }}^{(i)}$，分别是子目标、及路径问题的辅助成本函数(例如，碰撞避免)。 

![](/assets/embodied-ai/VLA/Action Tokenization/12.png)

对于每个阶段$i$，优化过程应找到一个末端执行器的姿态作为下一个子目标$e_{g_i}$，以及其对应的时间，同时生成一个姿态序列$\mathbf{e}_{g_{i-1}: g_{i}}$，以实现该子目标，并满足给定的ReKep约束和辅助代价。

- 抓取位置以及动作位姿与keypoint的对应需要RGBD配合（深度相机）。

#### **Marking Open world Keypoint Affordances，** [**Moka**](https://arxiv.org/pdf/2403.03174)


![](/assets/embodied-ai/VLA/Action Tokenization/13.png)


![](/assets/embodied-ai/VLA/Action Tokenization/14.png)


1. **High-Level Task Reasoning**: 输入观察image$s_0$+语言任务描述$l$，生成结构化的$K$个子任务描述，包含“instruction”，“object grasped”, “object unattached” and “motion direction”。
2. **Point-based Affordance Proposal**：

   1. Keypoint，基于object grasped, object unattached使用GroundedSAM提取object mask。首先使用GroundingDINO，和object prompt生成bounding box，接着bounding box被用作SAM的box prompt，获取object mask，以物品的边界点和中心点作为Keypoint。使用farthest point sampling和mask的几何均值点获得K+1个点。
   2. Waypoint，将图片划分为$5\times 5$的grid，用a, b, c, d, e表示从左到右，用1, 2, 3, 4, 5表示从下到上，Waypoint则通过从VLM预测所在的grid中采样获得。
3. **Low-Level Task Reasoning**：使用标注的图片和subtask描述以及Low-Level task备注prompt对VLM进行query获取motion reasoning（抓取点，功能点，目标点等）。
4. **Motion Execution**：

   1. Grasping phase：首先基于深度相机从object grasped的object对应的boundingbox中采样30个4-DoF grasp。接着基于相机的内外参数将VLM预测的抓取点从 2D 图像提升到基于机器人框架的抓取点。之后，根据提升的抓取点选择最近的抓取方案，对机器人执行 4-DoF 抓取。
   2. Manipulation phase：由于2D图像无法预测高度（top-down image），因此，为它们分配了 VLM 预测的高度。在最常见的桌面作场景中，只考虑航点与目标点处于同一高度（例如，推动）或高于目标点（例如，放置）的情况。

#### [**KAT**](https://arxiv.org/pdf/2403.19578)

**Observation**：（512，512，4）top-down RGBD images $o_i$

1. **Keypoint token**

   ![](/assets/embodied-ai/VLA/Action Tokenization/15.png)

   1. 使用DINO Vision Transformers (DINO-ViTs)从图像抽取信息丰富的特征描述。
   2. 使用Best Buddies Nearest Neighbours获取长为$K$的特征描述序列。这些序列特征在收集的observation中普遍，代表着特定的语义和几何结构（the handle of a mug, the cap of a bottle）。
   3. 通过最近邻搜索在新的observation中获取与$K$特征描述序列相似的特征描述。获取对应的像素，并借助深度相机将其转换为3D坐标。
2. **Action token**

用3元组的3D视点（单位米）表示末端机械臂位置$e_1 = [0.05, 0.0, 0.0]$, $e_2 = [−0.05, 0.0, 0.0]$, $e_3 = [0.0, 0.1, 0.0]$, $e = [e_1^T , e_2^T , e_3^T]$。

### **Regression heads**

### **Diffusion decoding**

#### [**Scaling cross-embodied learning: One policy for manipulation, navigation, locomotion and aviation**](https://arxiv.org/pdf/2408.11812)

#### [**Behavior generation with latent actions**](https://arxiv.org/pdf/2403.03181)

#### **$\pi 0$**

#### **Tinyvla**

### **Vector-quantized action**

#### **Minivla**

#### **Quest**

#### **Magvit**

### **$\pi 0$**[ **Fast/Fast**](https://arxiv.org/pdf/2501.09747)

**Frequency-space Action Sequence Tokenization**

#### **token如何影响VLA训练**

- **Binning-based action tokenization**动作tokenization的目标是定义一个映射$\mathcal{T}_{a}: a_{1: H} \rightarrow\left[T_{1}, \ldots, T_{n}\right]$，从连续动作序列$a_{1: H}$（维度为$|A|$）到大小为$|V|$的词汇表中的$n$个离散token $T \in|\mathcal{V}|$。对于高频率的机器人数据，这种tokenization方案是次优的：它很容易为每个动作块产生数百个token，从而使训练变得具有挑战性并导致推理速度缓慢。从根本上说，自回归模型被训练为在给定所有先前token的情况下预测下一个token。因此，它们的学习信号与$T_{i}$给定$T_{1: i-1}$的**边际信息**内容成正比。

  1. 对于给定的动作$a$，该方法独立地对每个维度进行离散化，将训练数据集中的值范围划分为$N$个均匀的箱，最常用的是使用$N =256$；
  2. 对于一个$D$维动作序列$a_{1:H}$，这种标记方案将应用于每个时间步，最终得到的token序列为$\mathcal{T}_{a}\left(a_{1: H}\right)=\left[T_{1,1}, \ldots, T_{1, D}, \ldots, T_{H, 1}, \ldots, T_{H, D}\right]$。

  - **Marginal Information**（边际信息）：在自回归模型中，预测下一个token$T_i$时，其信息量取决于它在给定前面所有token$T_{1: i-1}$后的不确定性。如果$T_i$能通过$T_{1: i-1}$完全预测（例如相邻token高度相关），则其边际信息趋近于零，模型无法从中学习有效的信号。
  - **High-Frequency Control**（高频控制）：在机器人控制中，高频意味着动作信号的时间步长更短（如每秒50步 vs. 每秒5步），相邻时间步的动作变化更小。

当使用简单的每时间步分词方案时，随着训练信号的控制频率增加，边际信息趋近于零。对于平滑信号，随着时间步变短，每个时间步的变化按比例减少。这极大地减慢了训练期间的收敛速度，并可能使拟合复杂的高频数据集具有挑战性。

实际此类挑战在之前的工作中已有观察。例如，OpenVLA 在低频的BridgeV2 和RT-1 数据集上效果良好，但在拟合高频的DROID 数据集时遇到了困难。

#### **时间序列压缩实现高效Action Tokenization**


![](/assets/embodied-ai/VLA/Action Tokenization/16.png)


![](/assets/embodied-ai/VLA/Action Tokenization/17.png)


1. 首先对输入动作进行标准化，使得每个动作维度在训练数据集中第1 和第99百分位的值映射到范围$[−1, . . . , 1]$；
2. 对每个动作维度分别应用离散余弦变换DCT，为了压缩DCT转换后的信号，可以简单地省略不重要的系数，这通过一个缩放和舍入操作来实现，其中缩放系数是一个超参数，用于在tokenization操作的损失性和压缩率之间进行权衡；
3. 在舍入操作之后，DCT系数矩阵通常是稀疏的，大多数条目为零，每个动作维度仅保留少数几个重要系数；
4. 为了真正实现压缩，必须将这个稀疏矩阵转换为一系列密集的token，故将矩阵展平为一个一维的整数向量，通过首先包括所有低频分量来交错动作维度，并训练一个字节对编码（BPE）分词器来无损地压缩成密集的动作token；

   1. DCT系数矩阵进行展平的顺序可能对策略训练产生重大影响，其有两种选择：
   
      1. 列优先展平，即首先连接每个维度的最低频率分量
      2. 或者行优先展平，即首先连接单个动作维度的所有频率分量原文选择前者，因为他们发现，在自回归预测期间首先预测表征输出序列整体形状的低频分量会导致更稳定的策略展开。
5. BPE 步骤“压缩”了零值分量，并在动作维度上合并了频繁出现的系数组合。之所以选择 BPE来压缩 DCT 矩阵，因为BPE有许多高效的实现，并且它可以生成一个固定大小的输出词汇表，可以轻松集成到现有的视觉-语言模型词汇表中以进行VLA 训练。

   1. tokenizer只有两个超参数：在舍入之前应用于DCT系数的比例和BPE压缩步骤的词汇量大小。作者发现这两个参数都不太敏感，并且在所有的单数据集tokenization实验中使用相同的值

![](/assets/embodied-ai/VLA/Action Tokenization/18.png)

#### **FAST+**

FAST分词器的唯一学习组件是 BPE 编码器的词汇表，这需要为每个新数据集进行训练，以便应用该分词器。虽然这个学习过程很快（通常只需几分钟），但它增加了使用 FAST 分词的额外负担。因此作者希望再训练一个通用动作分词器，它可以对来自任何机器人的动作片段进行编码。

1. **使用上述流程在一个大型跨形态机器人动作数据集上训练分词器，该数据集由大约一百万个1秒的动作片段组成，涵盖单臂、双手和移动操作机器人，具有关节和末端执行器控制动作空间以及各种控制频率。**
2. **通用动作分词器FAST+可以作为一个黑箱分词器应用于任何机器人设置的1秒动作序列。且实验评估显示，它与为单个数据集调优的分词器具有竞争力。**

```Python
  # HuggingFaceAutoProcessor 发布分词器
    from transformers import AutoProcessor
    tokenizer = AutoProcessor.from_pretrained(
        "physical-intelligence/fast",
        trust_remote_code=True
    )
    tokens = tokenizer(action_chunk)
```

- **具体在实现的时候，FAST仍然是将action token替换LLM词表中使用频率最少的同量的token，以实现action token在LLM词表的嵌入。**


[^Rt1]:[RT-1: ROBOTICS TRANSFORMER FOR REAL-WORLD CONTROL AT SCALE](https://arxiv.org/pdf/2212.06817)

[^Rt2]:[RT-2: Vision-Language-Action Models Transfer Web Knowledge to Robotic Control](https://arxiv.org/pdf/2307.15818)

[^Rth]:[RT-H: Action Hierarchies Using Language](https://arxiv.org/pdf/2403.01823)

[^openvla]:[OpenVLA: An Open-Source Vision-Language-Action Model](https://arxiv.org/pdf/2406.09246)

[^IL]:[Interactive Language: Talking to Robots in Real Time](https://arxiv.org/pdf/2210.06407)

[^Palm-E]:[PaLM-E: An Embodied Multi modal Language Model](https://arxiv.org/pdf/2303.03378)

[^pivot]:[PIVOT:Iterative Visual Prompting Elicits Actionable Knowledge for VLMs](https://arxiv.org/pdf/2402.07872)

[^rekep]:[ReKep: Spatio-Temporal Reasoning of Relational Keypoint Constraints for Robotic Manipulation](https://arxiv.org/pdf/2409.01652)

[^moka]:[MOKA: Open-World Robotic Manipulation through Mark-Based Visual Prompting](https://arxiv.org/pdf/2403.03174)

[^KAT]:[Keypoint Action Tokens Enable In-Context Imitation Learning in Robotics](https://arxiv.org/pdf/2403.19578)

[^scl]:[Scaling Cross-Embodied Learning: One Policy for Manipulation, Navigation, Locomotion and Aviation](https://arxiv.org/pdf/2408.11812)

[^BG]:[Behavior Generation with Latent Actions](https://arxiv.org/pdf/2403.03181)

[^FAST]:[FAST: Efficient Action Tokenization for Vision-Language-Action Models](https://arxiv.org/pdf/2501.09747)
