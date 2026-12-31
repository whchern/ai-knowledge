---
title: "Scaling Laws"
order: 2
updated: 2026-03-05
---

Scaling Laws揭示了模型性能与模型参数量、训练数据量以及计算资源之间存在着可预测的幂律关系。在对数-对数坐标系下，模型的性能（通常用损失 Loss 来衡量）与参数量、数据量和计算量这三个因素都呈现出平滑的幂律关系。

> Scaling laws的目的是通过研究小规模的规律，再将规律泛化到大模型之上，从而推导出大模型的规律，指导大模型的训练，本质上是大模型的消融实验。

blog:https://zhuanlan.zhihu.com/p/667489780

blog:[大语言模型中的第一性原理：Scaling laws](https://zhuanlan.zhihu.com/p/671327709?utm_campaign=shareopn&utm_medium=social&utm_psn=2012847914356078539&utm_source=wechat_session)

video:[大模型进化论07: 深度拆解 Scaling Law | 为什么“大力出奇迹”是科学而非运气？| OpenAI 凭什么敢豪赌？](https://www.bilibili.com/video/BV17SF8zhE4n/?spm_id_from=333.337.search-card.all.click&vd_source=4cb5d16c51bc8e4e6aa6a2e79c317041)

1. **对于Decoder-only的模型，计算量$C$(Flops), 模型参数量$N$, 数据大小$D$(token数)，三者满足: $C≈6ND$。**

   ![](/assets/Fy4ybdxKDo34R4xrYiGc8FCcnkc.png)

   ![](/assets/C6A4bNNCVoH0wsxEeJOcrLLQn2d.png)
2. **【独立幂律】对于计算量$C$，模型参数量$N$和数据大小$D$，当不受其他两个因素制约时，模型性能与每个因素都呈现幂律关系。**

![](/assets/ZH3Vb3RnDo2jzyx7yRRcJvxtnld.png)


$$L(C_{\mathrm{min}}) = (C_c^{\mathrm{min}} / C_{\mathrm{min}})^{\alpha_C^{\mathrm{min}}} \quad L(D) = (D_c / D)^{\alpha_D} \quad L(N) = (N_c / N)^{\alpha_N}$$


> 【幂律理解】假设有样本$x_1, x_2, ..., x_n$采样自高斯分布$N(\mu, \sigma^2)$。用样本均值$\hat \mu$估计高斯分布的期望$\mu$。样本均值$\hat \mu$的定义如下：
> 

$$\hat \mu = \frac{\sum_{i=1}^n x_i}{n}$$

> 
> 
> 根据相关统计知识，下面等式成立：
> 

$$E[(\hat \mu - \mu)^2] = \frac{\sigma^2}{n}$$

> 


1. **【结构无关性】模型的最终性能主要与计算量$C$，模型参数量$N$和数据大小$D$三者相关，而与模型的具体结构(层数/深度/宽度)基本无关。**

   ![](/assets/ChxsbZkwroNeV3x132Oclunnnbg.png)
2. **【泛化能力的必然性】只要模型强预训练强，什么任务都强。这否定了“专用模型”的必要性(翻译、写作任务等)。模型的泛化能力，只与预训练的loss有关。只要训练集上的Loss下降，模型在测试集的Loss就会下降。**

   ![](/assets/UzqabwZbmoP0texbrmGcg6p2nwW.png)
3. **为了提升模型性能，模型参数量$N$和数据大小$D$需要同步放大，但模型和数据分别放大的比例还存在争议**。
4. **Scaling Law不仅适用于语言模型，还适用于其他模态以及跨模态的任务**

   ![](/assets/Tybtbw47ooaf1NxM2tpcQNyJnjd.png)

> 这里横轴单位为PF-days: 如果每秒钟可进行$10^{15}$次运算，就是1 Peta flops（1 Peta =$10^{15}$ ），那么一天的运算就是$10^{15}\times 24\times 3600=8.64×10^{19}$，这个算力消耗被称为1个Peta flops/day。


$$\begin{aligned}L(x) &= L_\infty + \left( \frac{x_0}{x} \right)^\alpha, \\L_\infty &\approx S(\text{True}) \quad \text{``Irreducible Loss''}, \\\left( \frac{x_0}{x} \right)^{\alpha_x} &\approx D_{\mathrm{KL}}(\text{True} \| \text{Model}) \quad \text{``Reducible Loss''}.\end{aligned}$$

1. 核心公式根据公式，增大$x$(例如计算量$C$)，模型整体loss下降，模型性能提升；伴随$x$趋向于无穷大，模型能拟合数据的真实分布，让第二项逼近0，整体趋向于$L_\infty$原Scaling law中将$L(D) = (D_c / D)^{\alpha_D} \quad L(N) = (N_c / N)^{\alpha_N}$两个公式粘合$L(N, D) = \left[ \left( \frac{N_c}{N} \right)^{\frac{\alpha_N}{\alpha_D}} + \frac{D_c}{D} \right]^{\alpha_D}$该变换为物理学常见处理方式，当参数趋于无穷时候退化为数据的幂律公式，当数据量趋于无穷时候退化为参数量的幂律公式。在固定数据量下，模型增大到一定程度后，收益会迅速消失(过拟合)。过拟合不是突然发生的，而是一个渐进的“撞墙”过程

   - 第一项$L_\infty$是指无法通过增加模型规模来减少的损失，可以认为是数据自身的熵（例如数据中的噪音）
   - 第二项$(x_0/x)^{\alpha}$是指能通过增加计算量来减少的损失，可以认为是模型拟合的分布与实际分布之间的差。

   ![](/assets/IrFxbE2I1owuN1xyjVrcKtYLnLg.png)

$$\begin{aligned}\alpha_N &= 0.076 \\\alpha_D &= 0.103 \\N_c &= 6.4 \times 10^{13} \\D_c &= 1.8 \times 10^{13}\end{aligned}$$


$$\delta L(N,D) \equiv \frac{L(N,D)}{L(N,\infty)} - 1$$

2. **当模型的参数量为$N$时，需要保证数据集大小$D$大于$(5\times 10^3)N^{0.74}$才能保证模型不会过拟合。**通过粘合公式，拟合数据可得到：定义$\delta L(N, D)L(N,\infty)$表示在无限数据下，损失的情况，因此该公式度量的是在数据集为$D$大小的情况下，过拟合的程度。该值越大，表示过拟合越严重，该值等于0，表示没有过拟合。然而，由于一些随机性，即使$D$已经足够的大，也不会导致过拟合，$L(N,D)$也不可能恰好等于零。因此，可以认为当$\delta L(N, D)$小于某个上界时，  就可以近似认为没有过拟合。这个上界通过估计$L(N,\infty)$的方差得到。即选择不同的随机种子，在足够大的数据集上训练，得到不同的性能$L$，以此估计出方差。在"Scaling Laws for Neural Language Models"中，作者估计的方差为0.02。$\delta L \approx \left( 1 + \left( \frac{N}{N_C} \right)^{\frac{\alpha_N}{\alpha_D}} \frac{D_C}{D} \right)^{\alpha_D} - 1 < 0.02$带入拟合值可得：$D \gtrsim (5 \times 10^{3}) N^{0.74}$该结果表明，每增加10倍的参数，大概要增加3倍的数据量。根据训练中不同模型的参数和数据量的组合，收集计算量与模型性能的关系。然后可以进一步获得<strong>计算效率最优时，即同样计算量下性能最好的模型规模和数据大小的组合，</strong>模型大小与计算量的关系，以及数据大小与计算量的关系。

   > 不同的数据集，tokenizer方法，token字典表大小会得到不同的拟合结果，方差估计结果。

   ![](/assets/KrRab2mzPoFLqRx0vmwcy6KFnGd.png)

   
   
   ![](/assets/O49absku7ot1yLxHfUscsC81n0c.png)
   
   
   **【动态批次大小】**  
   模型训练得越好(Loss 越低)，它能承受的 Batch Size 就越大。
   训练大模型时，不要用固定的 Batch Size。应该采用 Dynamic Batch Size 策略，随着训练进行不断加大 Batch size，以换取更快的训练速度，不浪费算力。
   
   

---

- 算力越多，应该训练越大的模型，而不是把小模型训练得更久。同样的步数，模型越大，Loss越低，大模型具有更高的样本效率。在看到同样多批次的数据(同样的步数)后，大模型能比小模型提取出更多的信息，从而使 Loss 降得更低。

  ![](/assets/FmnvbdE8XorpNVxXwtOcMyMsn4c.png)
- Scaling laws带来性能的可预测性，可以在有限的资源下进行小模型的验证，绘制曲线后延长曲线作为大模型的预估。Scaling laws指出模型增益的边际效益是递减的，这意味着约往后，同样的性能提升需要吞噬更多的算力资源

  ![](/assets/D3GubaaqkoofwZxnPrfc3cAwnnf.png)
- 计算量与模型性能呈现幂律关系

  
  
  ![](/assets/ADmcbvaSlo4lGgxjLJhc14DKnDf.png)
  
  
  > - 横轴是归一化之后的计算量，假设GPT4的计算量为1。基于10,000倍小的计算规模，就能预测最终GPT4的性能。
  > - 纵轴是"Bits for words", 这也是交叉熵的一个单位。在计算交叉熵时，如果使用以 2 为底的对数，交叉熵的单位就是 "bits per word"，与信息论中的比特（bit）概念相符。所以这个值越低，说明模型的性能越好。
  
  
- $N_{opt} \propto C^a, \quad D_{opt} \propto C^b$。计算效率最优时，模型的参数与计算量的幂次成线性关系，数据量的大小也与计算量的幂次成线性关系
- 根据$C=6ND$，可以推算出$a+b=1$，但是$a$,$b$分别是多少存在分歧。

  - OpenAI认为模型规模更重要，即$a=0.73$,$b=0.27$，
  - DeepMind在Chinchilla工作和Google在PaLM工作中都验证了 $a=b=0.5$ ，即模型和数据同等重要。
- 假定计算量整体放大10倍，OpenAI认为模型参数更重要，模型应放大$10^{0.73}$ (5.32)倍，数据放大$10^{0.27}$ (1.86)倍；后来DeepMind和Google认为模型参数量与数据同等重要，两者都应该分别放大$10^{0.5}$ (3.16)倍。
- **计算效率最优这个观点是针对训练阶段而言的，并不是推理阶段，实际应用中推理阶段效率更实用。**

  
  Meta在LLaMA的观点是：给定模型的目标性能，并不需要用最优的计算效率在最快时间训练好模型，而应该在更大规模的数据上，训练一个相对更小模型，这样的模型在推理阶段的成本更低，尽管训练阶段的效率不是最优的（同样的算力其实能获得更优的模型，但是模型尺寸也会更大）。根据Scaling Law，10B模型只需要200B的数据，但是作者发现7B的模型性能在1T的数据后还能继续提升。
  
- LLaMA工作的重点是训练一系列语言模型，通过使用更多的数据，让模型在有限推理资源下有最佳的性能。**确定模型尺寸后，Scaling Law给到的只是最优的数据量，或者说是一个至少的数据量，实际在训练中观察在各个指标上的性能表现，只要还在继续增长，就可以持续增加训练数据。**


**总结一句话：loss值不代表模型性能**


## Chinchilla Scaling Laws

在给定的计算预算下，为了达到最优性能，模型参数量和训练数据量之间存在一个最优配比。最优的模型应该比Scaling Laws认为的要小，但需要用多得多的数据进行训练。

> 一个 700 亿参数的 Chinchilla 模型，由于使用了比 GPT-3（1750 亿参数）多 4 倍的数据进行训练，其性能反而超越了后者。
