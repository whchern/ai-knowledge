---
title: "LLM 疑难杂症"
order: 5
updated: 2026-03-20
---

## LLM复读机问题

### 原因

1. **LLM 趋向于提高重复先前句子的概率**：当先前的 token 共享同一个句子级的上下文时，模型会学到一条捷径，直接复制该token。另一种解释就是Inudction Head机制，即模型会倾向于从前面已经预测word里面挑选最匹配的词。
2. **自我强化效应(self-reinforcement effect)**：重复的概率随着历史重复次数的增加而单调增加，最终重复概率稳定在某个上限值附近。
3. <strong>注意力机制的“自恋”倾向（Self-Attention Loop）</strong>LLM 的核心是 Transformer 架构，它依赖自注意力机制（Self-Attention）来决定下一个字写什么。

   - **正反馈陷阱：** 当模型生成了一个词或句子后，这个词就会进入“上下文”中。在预测下一个词时，模型会给已经出现的词分配权重。
   - **滚雪球效应：** 如果模型在概率分布上稍有偏差，重复了一次某个片段，那么在下一次预测时，这个片段在上下文中的“存在感”会瞬间飙升。注意力机制会不断加强这个片段的权重，导致模型认为“继续重复”才是概率最高的选择。
4. **解码策略的“短视”（Decoding Strategy）**

   - **贪婪搜索（Greedy Search）：** 这种策略每次只选概率最高的那个词。如果模型陷入一个局部最优的循环（比如 A 后面最可能是 B，B 后面最可能是 A），贪婪搜索就永远跳不出“A-B-A-B”的怪圈。
5. <strong>训练数据的“后遗症”</strong>大模型是在海量互联网数据上训练出来的。

   - **低质量数据：** 网页抓取的数据中充斥着大量的重复内容（比如广告、SEO 堆砌、说明书、格式化文档）。
   - **模式过拟合：** 如果训练数据中某种重复模式（如：列表格式、特定的起首语）出现频率极高，模型在遇到类似语境或感到“困惑”时，就会退化到这些最稳妥、最熟悉的模式中去。

### 解决方法

#### 训练

1. 多样化训练数据：确保模型训练时使用的数据具有多样性，避免过度依赖某些特定的文本或风格；
2. 增加训练约束

通过构造伪数据，即短语重复、句子重复等伪数据，如短语或句子重复 N 遍，然后设计重复惩罚项来抑制大模型生成重复句子。


$$\mathcal{L}_{DIRTTO}^{n,l}\left(P_{\theta}(x_{n,l}|\mathbf{x}_{&lt;n,l})\right) = -\log\left(1 - \textbf{|}P_{\theta}(x_{n,l}|\mathbf{x}_{&lt;n,l}) - \lambda \cdot P_{\theta}^{*}(x_{n-1,l}|\mathbf{x}_{&lt;n-1,l})\textbf{|}\right)$$


重复惩罚项通过设计损失函数来达成，其中是惩罚因子λ

- 对于开放式生成，推荐取值为 0.5
- 对于总结摘要类任务，取值为 0.9 性能更好。

> 从公式直观上看，下一次的概率会被惩罚为接近上一次输出概率的$λ$倍，因此被惩罚的应该是只有上一个输出词的概率，而不能是整个词表的词。

```Python
# 构造随机重复的特征
sample, P, L, N, K = self.re_orgnize_sentence(sample)
# 基于构造的重复特征进行预测
net_output = model(**sample['net_input'])
 
……….
 
## 计算损失函数
# 获取重复的基线概率信息
gt_probs, mask, valid_tokens = self.obtain_rep_baseline_prob(model.get_targets(sample, net_output), target_probs.detach(), P, L, N, K)
# 损失函数公式套用
one_minus_probs = torch.clamp((1.0 - torch.abs((target_probs - gt_probs*self.rep_reduce_gamma))), min=1e-20)
loss = -torch.log(one_minus_probs) * mask
loss = loss.sum()
```

#### 推理

1. [Beam search](/nlp/LLM/Generation/Beam Search)
2. [Random Search & Temperature & Penalty](/nlp/LLM/Generation/模型参数)

## **灾难性遗忘（Catastrophic Forgetting，CF）**

在深度学习和人工智能领域中，“灾难性遗忘”（Catastrophic Forgetting）是指当神经网络在增量学习（Incremental Learning）或持续学习（Continual Learning）过程中遇到新任务时，往往会显著遗忘之前所学的任务知识。这种现象在需要模型长期积累知识的应用场景中尤为显著，如自动驾驶 、机器人控制和人机交互等。

### 原因

灾难性遗忘主要源于神经网络的参数更新机制。在深度学习模型 中，学习新的任务意味着调整模型的权重参数，使其适应新数据。然而，这种调整过程会干扰或破坏已学习任务的权重分布，导致模型无法再正确执行之前的任务。这种现象可以通过以下几个方面理解：

- **参数干扰**：神经网络的学习依赖于梯度下降法。新任务的训练数据会影响网络的权重更新，这种更新可能会对已经优化好的参数产生负面影响，导致模型对旧任务的性能下降。
- **共享表示空间**：神经网络中的不同任务通常共享同一个表示空间。新任务的学习会改变这个共享空间的结构，使得旧任务的特征表达能力下降。
- **过度拟合新任务**：当模型被过多地训练在新任务上时，模型可能会过度拟合新任务的数据，从而削弱它对旧任务的泛化能力。

### 解决方法

#### 数据回放（Data Replay / Rehearsal）

最直接也最有效， 在训练新数据时，顺便塞进一小部分旧的训练数据（或者由原模型生成的伪数据）。强迫模型在优化新目标的同时，必须兼顾旧目标的准确性。

#### 参数高效微调

1. [PEFT](/nlp/LLM/Training Strategy/PEFT)

#### 正则化

1. **弹性权重保持（Elastic Weight Consolidation, EWC）**：通过在训练过程中对重要参数施加较大的正则化约束，以减少这些参数的变化，从而保护旧任务的知识。EWC通过计算费舍尔信息矩阵（Fisher Information Matrix, FIM）$F$，对重要参数施加额外的损失项：$L_{EWC} = \sum_i \frac{\lambda}{2} F_i (\theta_i - \theta_i^*)^2$$F_i$代表了参数$\theta_i^*$在旧任务上的重要性。

   > [ref][终身持续学习-可塑权重巩固（Elastic Weight Consolidation）](https://zhuanlan.zhihu.com/p/86365066)
   > 
   > FIM定义为：
   > 

$$F=\mathbb{E}\left[\left(\frac{\partial \mathcal{L}(\theta,x)}{\partial \theta}\right)^2\right]=\frac{1}{|D|}\sum_{d\in D}\left(\frac{\partial \mathcal{L}(\theta,x)}{\partial \theta}\right)^2$$

   > 
   > 
   > $\mathcal{L}(\theta,x)$为参数为$\theta$的模型在数据$x$上的损失，FIM实际为二阶导数估计的近似，在EWC中，参数重要性用二阶导来评估
   > 

$$\mathbb{E}\left[\frac{\partial ^2\mathcal{L}(\theta,x)}{\partial \theta^2}\right]=\frac{1}{|D|}\sum_{d\in D}\frac{\partial \mathcal{L}^2(\theta,x)}{\partial \theta^2}$$

   > 
   > 
   > 机器学习在贝叶斯的视角下，目的都是为了最大化后验概率$p(\theta|D)$，假设有两个独立的训练集，$D=\{D_A, D_B\}$，考虑贝叶斯公式，有：
   > 

$$\begin{aligned}\log p(\theta|D) &= \log p\left(D_{A}, D_{B}|\theta\right) + \log p(\theta) - \log p\left(D_{A}, D_{B}\right) \\&= \log p\left(D_{A}|\theta\right) + \log p\left(D_{B}|\theta\right) + \log p(\theta) - \log p\left(D_{A}\right) - \log p\left(D_{B}\right) \\&= \log p\left(D_{B}|\theta\right) + \log p\left(\theta|D_{A}\right) - \log p\left(D_{B}\right)\end{aligned}$$

   > 
   > 
   > 则优化目标是最大化任务$B$（新任务）的似然概率的同时保持任务$A$（旧任务）后验概率的最大化。
   > 
   > 假设$p\left(\theta|D_{A}\right)$关于参数服从高斯分布，均值为$\mu$，方差为$\sigma$,把$p\left(\theta|D_{A}\right)$写成一个关于$\theta$的函数
   > 

$$p\left(\theta | D_{A}\right)=\frac{1}{Z} f(\theta)$$

   > 
   > 
   > $Z$为归一化系数，对它的似然函数进行泰勒展开
   > 

$$\begin{aligned}\log f(\theta) = \log f\left(\theta^{*}\right) &+ J_{\log f}\left(\theta^{*}\right) \cdot\left(\theta-\theta^{*}\right) + \frac{1}{2} \cdot\left(\theta-\theta^{*}\right)^{T} \cdot H_{\log f}\left(\theta^{*}\right) \cdot\left(\theta-\theta^{*}\right) \\&+ R_{n}(\theta)\end{aligned}$$

   > 
   > 
   > $\theta^*$为任务A上优化好的参数，因为在任务 A 上，模型优化到了最优，损失函数很小，一阶导很小，近似为 0，并且三阶及以上的项，在 $θ$ 变化不大的情况下都可以近似为 0，因此只保留二阶项和零阶项。
   > 

$$\begin{gathered}\log f(\theta) \approx \log f\left(\theta^{*}\right)-\frac{1}{2} \cdot\left(\theta-\theta^{*}\right)^{T} \cdot F_{\log f}\left(\theta^{*}\right) \cdot\left(\theta-\theta^{*}\right) \\F_{\log f}=-H_{\log f}\left(\theta^{*}\right)=∇^2\log p(θ∣D_A) \\\log p(θ∣D_A)=\log p(D_A∣θ)+\log p(θ)−\log p(D_A) \\求二阶导数：H=∇^2\log p(D_A∣θ)+∇^2\log p(θ)\end{gathered}$$

   > 
   > 
   > 由于先验项在每个参数分量一致，可以做统一的忽略，则费舍尔信息矩阵转换为对似然函数的二阶导数
   > 
   > 对上面的公式取指数，可获得：
   > 

$$\begin{aligned}f(\theta) \approx \frac{1}{Z} f\left(\theta^{*}\right) \cdot e^{-\frac{1}{2}\left(\theta-\theta^{*}\right)^{T} \cdot F_{\operatorname{Inf}}\left(\theta^{*}\right) \cdot\left(\theta-\theta^{*}\right)}\end{aligned}$$

   > 
   > 
   > 为高斯分布，$p\left(\theta | D_{A}\right)$，它是服从一个 $\mu=\theta^{*}$，$\frac{1}{\sigma^{2}}=F_{\log f}\left(\theta^{*}\right)$ 的高斯分布，而最大化 $p\left(\theta | D_{A}\right)$ 就等价于最大化 $\log f(\theta)$。
   > 
   > 因为 $\log f\left(\theta^{*}\right)$ 是个常数，因此，最大化 $p\left(\theta | D_{A}\right)$ 最终等价于最大化
   > 

$$-\frac{1}{2} \cdot\left(\theta-\theta^{*}\right)^{T} \cdot F_{\log f}\left(\theta^{*}\right) \cdot\left(\theta-\theta^{*}\right)$$

   > 
   > 
   > 最终，导出损失函数：
   > 

$$\begin{aligned}\mathcal{L}_{old} &= \frac{\lambda}{2} \sum_{i} F_{\ln f}\left(\theta^{*}\right)_{i, i}\left(\theta_{i}-\theta_{i}^{*}\right)^{2} \\F_{\ln f}\left(\theta^{*}\right)_{i, j} &= \frac{\partial^{2} \mathcal{L}(d, \theta^*)}{\partial \theta^*_{i} \partial \theta^*_{j}} \nonumber\end{aligned}$$

   > 

#### 模型架构改进

- **动态扩展网络（Dynamic Network Expansion）**：通过增加新的网络结构，如添加新的神经元或层，专门用于学习新任务，而不干扰旧任务的网络部分。这种方法在实际应用中能够显著减少旧任务的遗忘，但也会带来模型规模增加的问题。
- **多头网络（Multi-head Networks）**：为每个任务设计不同的输出头（Output Head），这样新任务的学习不会直接影响旧任务的输出，从而减少灾难性遗忘的风险。这种方法在多任务学习中得到了广泛应用，尤其是在分类任务中表现出色。
- <strong>架构隔离（Parameter Isolation）：</strong>为不同的任务分配不同的神经元或子网络（例如使用 MoE 混合专家模型）。

#### 知识蒸馏

## **LLM 幻觉**

[ref][《一文读懂：大语言模型LLM的幻觉问题》](https://mp.weixin.qq.com/s?__biz=Mzg5MzczMjc3Nw==&mid=2247489364&idx=1&sn=22721b120e7e4137baf26b922f3dbb55&chksm=c02b0592f75c8c84c793252a80e6a131c45daa6b239af669f92d0ba66ee3960838ed91ecad2d&token=582854639&lang=zh_CN#rd)

[ref] [LLM幻觉完全指南【2026】- 理解、检测与消除AI胡说八道](https://qubittool.com/zh/blog/llm-hallucination-complete-guide)

- **幻觉定义**：LLM生成看似合理但实际错误或虚构的内容

### 综述

1. [A Survey on Hallucination in Large Language Models: Principles, Taxonomy, Challenges, and Open Questions](https://arxiv.org/abs/2311.05232)
2. [Siren’s Song in the AI Ocean: A Survey on Hallucination in Large Language Models](https://arxiv.org/pdf/2309.01219)
3. [Cognitive Mirage: A Review of Hallucinations in Large Language Models](https://arxiv.org/pdf/2309.06794v1)

### 分类

1. 分类 1 

   - **输入冲突幻觉**：是指生成的内容与用户提供的输入不符；
   - **上下文冲突幻觉**：是指生成的内容与之前生成的信息相矛盾；
   - **事实冲突幻觉**：是指生成的内容与已知的世界知识不符。
2. 分类 2

   - 事实性幻觉
   - 忠实度幻觉
   
     - **事实型幻觉包括事实不一致、事实捏造；忠实度幻觉又包括：指令-答案的不一致、文本不一致，以及逻辑不一致。**
3. 分类 3

   - 事实性错误（Factual Hallucination）：模型生成与现实世界事实不符的内容。
   - 逻辑矛盾（Logical Inconsistency）：模型在同一回答或对话中产生自相矛盾的陈述。
   - 虚构引用（Fabricated References）：模型编造不存在的来源、论文、书籍或专家言论。

### 原因

1. 数据

   - 预训练数据与参数知识缺陷：预训练阶段模型从海量网页语料吸收并参数化世界知识，其中不可避免地混入过时、偏见或伪信息；当检索不到正确知识或记错了知识时，就更易产生产出貌似流利却与事实相违的内容。
   
     - **数据质量参差不齐**：互联网数据包含大量错误信息
     - **知识截止日期**：模型无法获取训练后的新信息
     - **数据偏差**：某些领域的数据量远多于其他领域
   - 数据利用：LLMs 往往会捕捉到虚假的相关性，在回忆知识（尤其是长尾信息）和复杂推理场景中表现出困难，从而进一步加剧幻觉。
2. 训练

   - 预训练阶段：LLMs在这一阶段学习通用表征并捕捉广泛的知识，通常采用基于transformer的架构，在庞大的语料库中进行因果语言建模。但是，固有的架构设计和研究人员所采用的特定训练策略，可能会产生与幻觉相关的问题。
   - 对齐阶段：一般涉及两个主要过程，即监督微调和从人类反馈中强化学习（RLHF）。虽然对齐能显著提高 LLM 响应的质量，但也会带来产生幻觉的风险，主要分为两方面：能力不对齐（Capability Misalignment）和信念不对齐（Belief Misalignment）。SFT像“行为克隆”，会把“凡问必答”的风格学进去；RLHF中的偏好学习也可能强化“迎合”而非求真，出现“阿谀型（sycophancy）”错误，模型更愿意顺着用户预期而不是坚持真实，从而诱发幻觉。
3. 推理

   - 解码策略固有的随机性（Inherent Sampling Randomness）：比如采用采样生成策略（如top-p和top-k）引入的随机性也可能导致幻觉的产生。为增加多样性的采样式解码（top‑p、top‑k）引入随机噪声，会“提高幻觉出现的概率”；一旦前面走错，模型还会为了自洽而继续堆叠错误，出现“滚雪球”。
   - 不完善的解码表示（Imperfect Decoding Representation）：在解码阶段，LLM 使用顶层表示法预测下一个标记。然而，顶层表示法也有其局限性，主要表现在两个方面：上下文关注不足（Insufficient Context Attention）和Softmax瓶颈（Softmax Bottleneck）。

### 解决方法

#### 训练

- 预训练数据治理：在可操作层面，着重“筛选/上采样高事实源、过滤低质网页”，因为当前超大规模语料难以逐条人工校验；现状是“更多依赖启发式规则做数据选择与过滤”，以在源头压低错误记忆的基线。
- SFT 阶段的“诚实导向”：在指令调优数据中混入“承认未知/表达不确定”的诚实样本，或通过对比式训练拉开“真实 vs 非真实”表示空间，缓解“凡问必答”的强答诱因；将诚实样本引入 SFT 数据。
- RLHF 阶段的奖励设计：在偏好学习中专门为“求真/表不确定/适度拒答”设计奖励，鼓励模型探索并表达自己的知识边界，而不是盲目强答；专门为缓解幻觉而设计奖励函数。

#### 推理

1. <strong>（外部知识注入）</strong>RAG
2. <strong>（外部知识注入）</strong>强制引用溯源：要求模型在给出任何事实性陈述时，必须提供其信息来源。
3. <strong>（外部知识注入）</strong>工具使用（Tool Use / Function Calling）：不要让模型去“猜”它不知道的事情，而是赋予它调用外部工具（如搜索引擎、代码解释器、数据库）的能力，让它用**真实世界的反馈**来校准自己的输出。
4. <strong>（模型生成调优）</strong>提示工程优化：系统提示中显式禁止编造、必要时先思后答（如逐步推理），配合对“层/头/激活”的浅层探测与干预，有助于把握事实注意与抑制强答。
5. <strong>（模型生成调优）</strong>温度参数调节：贪婪解码在事实性上往往优于高随机采样；因此可降低温度、或采用面向事实的核采样等保守策略来抑制幻觉基率。
6. <strong>（模型生成调优）</strong>鼓励表达不确定性（Uncertainty Calibration）：训练或引导模型，在面对不确定的问题时，学会使用“可能”、“似乎”、“根据我的知识截止日期”等措辞，而不是给出斩钉截铁的错误答案。
7. <strong>（多模型相互校验）</strong>多模型交叉验证：使用多个模型验证输出的一致性
8. <strong>（外部工具校验）</strong>事后校正（Verify‑then‑Edit）：将模型的中间答案交给“修正器”（可再检索与多工具互证），对可疑片段进行针对性改写与标注来源；论文称这是“常见实践之一：构造一个辅助修正器，在后处理阶段纠正幻觉”。
9. <strong>（模型自我校验）</strong>验证链与推理时干预：通过“先规划验证问题、再逐项核验、最后修订回答”的验证链（COVE），或在推理期对与“事实性相关”的内部方向做小幅激活干预（ITI），都能显著压低幻觉
