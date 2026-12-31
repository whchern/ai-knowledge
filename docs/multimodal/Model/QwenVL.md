---
title: "QwenVL"
order: 4
updated: 2026-03-24
---

## [Qwen-VL](https://arxiv.org/pdf/2308.12966): A Versatile Vision-Language Model for Understanding, Localization, Text Reading, and Beyond

### 模型结构

![](/assets/CK26bTwZeoaRNOxg8nycsdxWnZc.png)

- 使用一层的learnable query embs + cross entropy方式进行视觉特征筛选

### 训练

1. 单任务大规模预训练（Pre-training ），主要使用大量网上抓取和内部的图文pair数据做预训练，训练数据有1.4B，英文数据占比77.3%，中文占比22.7%，训练数据的图片统一处理成$224\times 224$的尺寸。该阶段LLM模型参数是frozen的，ViT和Cross-Attention层的参数是激活更新的，这个阶段主要通过大规模数据训练模型的vision模态对齐语言模型的能力。
2. 多任务预训练（Multi-task Pre-training），这个阶段使用了更高分辨率、更高质量的数据，同时引入图文混排的数据。该阶段是个多任务的预训练阶段，包括7个任务，其中有6个Vision任务（包括Captioning ，VQA，grounding等）和1个文本生成任务，这个阶段模型是全参数激活的。该阶段之所以引入文本生成任务，主要是为了保证模型的通用文本处理能力。该阶段的训练数据，Vision数据的分辨率从$224\times 224$提升到$448\times 448$  ，数据做了精选处理，包括多模态数据69M和 文本数据7.8M。第二阶段的数据量比第一阶段少了2个量级。该阶段训练完成后，最终产出了Qwen-VL base模型。
3. 指令微调（Supervised Fine-tuning)，主要提升模型的指令遵循能力和对话能力。在这个阶段作者对数据做了些数据增强，通过人工标注、模型生成和策略拼接等方式构造多模态的多轮会话数据。该阶段指令集数据共收集了350K。

![](/assets/E7ohbwPA4oTbHmxlWTacrImPnmh.png)

## [Qwen2-VL](https://arxiv.org/pdf/2409.12191): Enhancing Vision-Language Model’s Perception of the World at Any Resolution

\>>>阅读参考：

1. https://zhuanlan.zhihu.com/p/1933972933514105880
2. https://zhuanlan.zhihu.com/p/1936498639875871293

### 模型结构

![](/assets/HwmzbQW66oIDZJxDvzmcQx5hn7b.png)

#### **原生动态分辨率**

单一分辨率 -> 任意分辨率， Qwen-VL模型输入只接受单一分辨率的图片，Qwen2-VL可输入不同分辨率的图像，避免了Vision数据适配单一分辨率而导致的失真问题。

![](/assets/TNXSbn7PTom4C4xAoxyciiPlnZf.png)

> 传统的ViT会将任何图片数据都处理成定长的Patch序列，然后输入给Vision Encoder，这种统一定长的输入是对硬件计算非常友好的，非常好组Batch，并且不需要任何padding处理。Batch序列中每个位置的计算都是有效的。
> 
> 而对于上面提到的原生动态分辨率方法会将不同图片处理成不同长度的Patch序列。对于不同的长度的输入，做并行计算时，我们自然会想到类似于文本数据的操作，对数据做padding，再Feed给模型。但这相比传统的ViT方法（无Padding）会更慢（因为为了适配一个Batch中最长的序列，要做适当的Padding处理，导致会有些冗余计算）。因此这并不是一个完美的方法。

1. **Patch' Pack保留原生分辨率**把不同图像的多个patch打包到一个序列，能保留不同图片的可变分辨率。同时在一个次序列计算中同时可处理多个图像，提升了模型计算的吞吐，在性能上始终优于传统的ViT。其性能提升主要来源于Pack处理后，一个序列包括多个图片能同时计算，使得在固定计算预算下，动态分辨率方法能训练更多样本，从而带来更好的性能。

   > 举例：假设我们5张图片：$I_1 \sim I_5$  ，且patch长度为：$2\sim 6$  ，即图片Patch后长度为：$\{I_1:2, I_2:3, I_3:4,I_4:5, I_5:6\}$  。为了描述简单，我们假设模型设置Batch_Size=2，并且正好处理这5张图片到一个Batch中。则可进行如下pack：

   ![](/assets/WyShbOtK5oSEKzxqQsTcsNNdnIe.png)

   - 通过设置Attention Mask保证同Sequence中各图片计算隔离。
   
     ![](/assets/PgX1bXFbTofq44xRh6dcZEu4nTh.png)

#### 位置编码

- **Vision Encoder位置编码**：绝对位置编码 -> 相对位置编码，从二维三角位置编码升级到二维RoPE位置编码，RoPE对长序列有更好的泛化能力，有利于提升对长序列Vision特征的建模能力。
- **LLM主体模型位置编码**：1D->3D RoPE，引入多模态旋转位置编码技术（M-RoPE），刻画多模态(时序、高、宽)三维数据。进一步提升对时空数据的建模能力。

  ![](/assets/JsG4bIBGJoCZzSxFLvScUU3VneB.png)

#### 输入投影层：压缩Vision token + MLP Adapter

Cross-Attention架构适合处理固定长度的$k$，$v$，$k$，$v$当长短不一时，是不适合做Attention计算的。而Qwen2-VL通过原生动态分辨率方法处理的每个图片的token序列恰恰是变长的，无法使用Cross-Attention架构做特征压缩处理。

Qwen2 VL对**空间位置临近**的patch特征做拼接，再经过2层MLP线性变换，这样将原来长度为$n$的序列，可压缩到  $n/4$，最终将压缩后的特征序列输入给LLM模型。

![](/assets/Dp2gbxG3KoK8vfxy4HbctFYnnBZ.png)

为了区分Vision token和文本token，Qwen2-VL也引入了两个特殊的token `|&lt;vision_start>|` 和 `|&lt;vision_end>|` 来标识Vision token。

![](/assets/JyqrbjruooBWvgx751FcfJu2nAf.png)

#### 统一的图像和视频理解框架

Qwen2-VL统一了视频和图像的理解框架，能混合输入图像和视频数据进行理解。为了保证图片和视频的处理一致，对视频和图像分别做如下处理：

- 视频处理：以每秒两帧的速率对视频进行采样，最终可采样偶数个帧序列。对于长视频为了平衡序列长度和计算效率，通过动态调整每一帧的分辨率，将视频总token限制在16K以内。
- 图像处理：对图像做复制操作，使得单一图片，变成一个时序为2的帧序列。

使用3D的卷积对帧序列做特征抽取，如图所示，每两张图片为一组进行卷积操作抽取特征。这样通过将卷积核扩充了时序维度，可以进一步压缩序列长度，因此也能进一步提升模型处理更多帧的能力。

![](/assets/Dq4CbGhEbozbOOx3TpYcTkRRnJb.png)

### 训练

- **统一多模态数据**： 单图片 -> 统一图片和视频，统一框架处理图片和视频数据，进一步提升对真实世界认知和理解能力。
- **训练数据**： 1.4B -> 1.4T，数据量提升了3个量级，同时数据覆盖了多领域任务。


## [Qwen2.5-VL](https://arxiv.org/pdf/2502.13923)

### 模型结构

![](/assets/QJPqbEU1zoUgzcxOnz5cr4zonrh.png)

**相对Qwen2 VL的修改：**

- 提升时间和空间的感知能力

  - **空间感知能力：** Qwen-VL在做一些grounding任务时，会将box的坐标点做$(0,1000)$的规范化处理，在2.5版本中，不进行坐标归一化，而是使用实际的像素点来表示坐标，这样能是模型学习到图像的真实尺寸信息。
  - <strong>时间感知能力：</strong>Qwen2-V引入了一个M-RoPE三维的位置编码，在做时序维度的位置编码处理时，跟空间维度的位置编码是一致的：对于一个模态的起始位置的position ID，是相对于前面模态三维ID中最大的ID再加1得到。这对于时序维度的ID处理其实是不合理的，视频的时间是有绝对含义的，所以2.5**对时间维度的位置ID，采用了绝对位置编码**。同时也引入了动态帧的技术，每秒随机动态采集帧序列，使得模型能够通过不同时间ID的间隔，来学习时间的节奏。
- 更简洁高效的视觉编码器

  - **从头训练了一个原生动态分辨率的 ViT**。
  - **引入了窗口注意力机制**，有效减少了 ViT 端的计算负担。在 ViT 设置中，只有四层是全注意力层，其余层使用窗口注意力。最大窗口大小为$8\times8$，小于$8\times8$的区域不需要填充，而是保持原始尺度，确保模型保持原生分辨率。
  - **简化整体网络结构**，ViT 架构与采用了 RMSNorm 和 SwiGLU 结构。

### 5.总结

### 训练方式

Qwen2.5-VL包含pre-traing和post-traing两个流程。

其中pre-training包含三个阶段：

- 第一阶段训练ViT+Merger对齐文本和图像两个模态
- 第二阶段使用更多样化的数据和任务上训练所有参数，使模型能处理更复杂的任务
- 第三阶段在更长序列的输入上训练模型，使模型能够应对长序列输入

post-training包含两个阶段：

- SFT: 指令微调，增强模型遵循人类指令的能力
- DPO：只使用纯文本和文本+图像的输入形式进行训练，增强对人类偏好的学习能力


## Qwen3 VL


### 训练差异

| 差异维度 | Instruct 模型 (非思考模型) | Thinking 模型 (思考模型) | **for agentic capabilities（原文没有明确说明使用在哪个类型的模型）** |
|-|-|-|-|
| **SFT数据格式** | **标准格式 (Standard Formats)**  <br/>120 万条Standard Formats的数据。数据按照 1:2 的比例由纯文本（1/3）和多模态图文/视频数据（2/3）组成。  <br/>侧重于广泛的真实世界应用场景，包含多语言样本，并涵盖从单图到多图序列的单轮与多轮对话。  <br/>该数据中有大量空间推理，图像基础推理，视觉基础推理问答数据 | **精心策划的长思维链（Long-CoT）**  <br/>视觉-语言样本与纯文本样本之间保持约 1:1 的比例  <br/>多模态部分在涵盖视觉问答（VQA）、光学字符识别（OCR）、2D/3D 视觉定位（grounding）以及视频分析等成熟领域的同时，特别侧重于丰富与 STEM（科学、技术、工程和数学）以及智能体工作流（agentic workflows）相关的任务 | 对 Qwen2.5-VL-32B 进行了监督微调训练模型模仿视觉智能体的行为模式：think →act →analyze →answer&结合工具使用的多轮强化学习（RL）方法。训练所得的 Qwen2.5-VL-32B 视觉智能体进行知识蒸馏，从而生成一个规模更大、多样性更丰富的数据集数据集包含约 12 万条多轮智能体交互记录，涵盖了更广泛的视觉任务范围  <br/>数据冷启动SFT 与结合工具的 RL 训练流程，对 Qwen3-VL 进行后续训练。 |
| **RL** | **General RL**  <br/>提升模型的指令遵循能力和人类偏好对齐。  <br/>涵盖了 VQA（视觉问答）、图像描述、OCR（光学字符识别）、文档解析、视觉定位（Grounding）以及时钟识别等任务。  <br/>奖励机制：  <br/>Rule-Based Reward  <br/>Model-Based Reward (Qwen2.5-VL-72B-Instruct 或 Qwen3作为judgers) | **Reasoning RL**  <br/>涵盖数学、编程、逻辑推理、视觉定位（Visual Grounding）和视觉谜题等领域。每项任务的设计都确保其解决方案可以通过预设规则或代码执行器进行确定性验证。  <br/>强化学习算法：**SAPO**，一种平滑且自适应的策略梯度方法，在各类文本及多模态任务中，以及在不同规模和架构的模型上，均展现出了持续且稳健的性能提升效果。  <br/>奖励机制：  <br/>reward logic is implemented per task  <br/>No Explicit Format Rewards（use task-specific format prompts to guide model outputs to the required formats ）  <br/>Language Consistency Penalty | **Thinking with Images**  <br/>结合工具使用的多轮强化学习（RL）方法  <br/>奖励机制：  <br/>Answer Accuracy Reward（Qwen3-32B as judge）  <br/>Multi-Turn Reasoning Reward（Qwen2.5-VL-72B as judge）  <br/>Tool-Calling Reward （任务工具调用次数对比，次数由Qwen2.5-VL-72B离线预先确定） |

## 参考

[多模态技术梳理：Qwen-VL系列](https://zhuanlan.zhihu.com/p/25267823390)

[QWenVL系列-QWenVL、QWen2-VL、QWen2.5-VL](https://zhuanlan.zhihu.com/p/1893959664720408872)
