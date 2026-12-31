---
title: "DLP, Deep Latent Particle"
order: 1
updated: 2026-03-16
---

[Unsupervised Image Representation Learning with Deep Latent Particles](https://www.alphaxiv.org/abs/2205.15821)

![](/assets/aigc/DLP, Deep Latent Particle/01.png)


$$p_{\psi}=p_{\psi}(z_p|x)\times p_{\psi}(z_a|x)^2$$

1. Patch-wise Condition Prior/Prior Encoder区别于经典VAE设置标准高斯分布为先验，DLP将图像分成$K_p$个patch，并使用SSM Prior Network（SSM + CNN）去提取每个patch的位置均值$\mu_p$，而方差被设置为常数$\sigma_p=0.1p_{\psi}(z_a|x) \sim \mathcal{N}(0, I_d)$$p_{\psi}(z_p|x)$是$\mathcal{N}(\mu_p, \sigma_p)$，其中$\sigma_p=0.1$，$\mu_p$由SSM计算获得。

   - Keypoint过滤
   
     - 均匀采样目标数量
     - 使用启发式过滤：利用keypoint到patch中心距离大小进行top-K选择
     
       - **在平滑、无纹理的背景区域（比如一面纯白色的墙），空间 Softmax（SSM）计算出的激活值是均匀的，这会导致提取出的关键点不可避免地落在该 Patch 的正中心，选择距离远的keypoint可以一定程度保留与物品相关的keypoint。只有在有边缘、有纹理的物体区域，SSM 的激活中心才会偏离几何中心。**
2. Point encoder

CNN + FC 提取均值，方差，利用重参数技巧采样z

1. Appearance encoder对Point 采样的坐标进行STN到图像中心（一个坐标对应一个物品，有多个物品的图像）输入CNN+FN提取图像外形特征（d维）。
2. Docoder

解码器接受位置encoder输出+高斯maps（解决坐标的可微性，支持反向传播）

- 高斯图天然反映了“粒子的势力范围”。粒子所在之处就是高斯分布覆盖之处。这为模型提供了一种无需任何人工标注（无监督）就能自动把图像切分成“对象区域（前景）”和“非对象区域（背景）”的机制。

同时有添加bypass component（CNN 输出内容，FC输入前，涵盖了图像全局信息）作为背景内容补充

1. Glimpse Decoder用于补充物品形状特征，输入Appearance encoder输出采样经过FC+CNN后+Point encoder输出采样位置，使用STN反贴回原始位置

两种组合模式：

1. Masked model: concat[Φheatmap, α × Φgraph, (1 − α) × Φbypass] → Dupsample. The masks α are generated from the Gaussian heatmaps Φheatmap, and represent foreground.
2. Object-based model: α × Dglimpse + (1 − α) × (concat[Φheatmap, Φgraph] → Dupsample). The masks α are given by the alpha channel of Dglimpse.


---

#### 具体的推理和预测流程分为以下三步：

**第一步：将过去的视频帧压缩为“粒子”**

假设我们有视频的前两帧图像，记为 $I_{t-1}$ 和 $I_t$。

- 将 $I_{t-1}$ 输入到已经训练好且**冻结权重**的 DLP 编码器中，提取出第一帧的粒子状态：位置 $z_p^{t-1}$ 和 外观 $z_a^{t-1}$。
- 同理，将 $I_t$ 输入编码器，提取出第二帧的粒子状态：位置 $z_p^t$ 和 外观 $z_a^t$。
- 现在，我们将高维的图像序列，变成了低维的、结构化的粒子运动轨迹。

**第二步：在“潜空间（Latent Space）”中预测未来**

这篇论文的第 5.3 节（Particle-based Video Prediction）专门介绍了一个用于预测的模块：**门控图卷积网络（Gated GCN）**。

- **建图**：基于 $t-1$ 和 $t$ 时刻粒子的空间位置（欧氏距离），构建一个 KNN 图。
- **预测变化量（$\Delta$）**：将这个图输入到 GCN 中。GCN 的任务是通过学习粒子之间的交互（比如物理碰撞、运动惯性），预测出下一个时刻（$t+1$）粒子的**变化量**：位置偏移量 $\Delta z_p$ 和 外观变化量 \$\Delta z_a\$。
- **计算未来状态**：将预测出的变化量加到当前状态上，得到未来时刻的粒子表示：$z_p^{t+1} = z_p^t + \Delta z_p$$z_a^{t+1} = z_a^t + \Delta z_a$

*(注：在训练这个 GCN 时，由于没有真实的未来粒子作为 Ground Truth，作者是将预测的粒子解码成图像后，与真实的未来图像计算感知损失来优化 GCN 的。)*

**第三步：解码生成未来的图像**

现在我们拥有了预测出的未来粒子结构 $[z_p^{t+1}, z_a^{t+1}]$。

- 我们将这些预测的粒子送入<strong>之前已经训练好的 DLP 解码器（Decoder）</strong>中。
- 解码器会根据粒子的高斯热图和外观特征，在画布的对应位置“渲染”出各个物体。
- 最终输出的就是预测的未来图像 $I_{t+1}$。

---

#### **模型通过以下 4 个核心机制来“逼迫”关键点收敛到有意义的前景区域：**

1. 先验的启发式过滤（Heuristic Filtering in Prior）

这是最直接防止关键点掉入纯色背景的一步。

- **机制**：在先验网络生成候选关键点时，图像被切分成多个 Patch（图像块）。在平滑、无纹理的背景区域（比如一面纯白色的墙），空间 Softmax（SSM）计算出的激活值是均匀的，这会导致提取出的关键点不可避免地落在该 Patch 的**正中心**。
- **过滤**：为了避免这种无意义的点，作者使用了一种启发式策略——**优先保留那些距离各自 Patch 中心最远的点**。因为只有在有边缘、有纹理的物体区域，SSM 的激活中心才会偏离几何中心。这样，先验就天然倾向于向后验提供“有物体”的坐标建议。

2. 重构损失的压力（Reconstruction Loss Pressure）

VAE 的最终目标是**尽可能完美地重构输入图像**，而它能利用的信**息只有极少量的粒子**（瓶颈限制，Information Bottleneck）。

- **如果粒子落在背景上**：背景通常是大面积平滑或重复的纹理（如天空、马路）。如果把宝贵的有限粒子（比如总共只有 10 个）浪费在这些容易用全局特征（\$\Phi\_{bypass}\$）预测的地方，那么复杂的、高频的前景物体（如汽车、人脸细节）就会因为没有粒子去编码它们，而在重构时变成模糊的团块。这会导致巨大的重构误差（MSE 或 Perceptual Loss）。
- **最优解**：为了让重构损失降到最低，网络会被迫将粒子分配到图像中**信息密度最高、变化最剧烈**的区域（即前景物体）。

3. 解码器的“分工明确”（Decoder Specialization）

这在论文提出的两种解码架构中尤为明显：


- **对象模型（Object-based Model）**：在这个模型中，完全没有背景旁路（Bypass）。所有的重构都必须由粒子负责。局部解码器（\$D\_{glimpse}$）必须解码出带有透明度（Alpha 通道）的独立物体块。如果粒子提取在纯色背景上，$D\_{glimpse}\$ 渲染出的块在贴回画布时，对降低全局重构误差毫无帮助；只有当粒子定位在物体上，并准确解码出物体的形状和掩码时，模型才能成功重构复杂场景。
- **掩码模型（Masked Model）**：高斯热图生成掩码 \$\alpha\$。在 $\alpha \approx 1$ 的区域，网络被迫使用粒子特征（图特征）；在 $\alpha \approx 0$ 的区域，网络使用背景特征。如果网络把粒子放在背景上，它就是在强迫粒子去重构简单的背景，而让背景特征去猜测复杂的前景，这在优化上是一条死路。

4. 空间变换网络（STN）的局部采样

在外观编码器中，模型使用 STN 根据粒子的位置去原图上裁剪（Crop）出一块局部图像（Glimpse）来提取外观特征。

- 如果粒子定位在物体的中心或关键部位，STN 裁出的图像块将包含完整的局部结构（如一整只眼睛，或一辆完整的车），外观编码器很容易将这些结构化特征压缩为高斯分布。
- 如果粒子在背景上乱跑，裁出的要么是纯色，要么是物体残缺的边缘，这些特征在后续解码时既不稳定，也无法用于组合出有意义的整图。
