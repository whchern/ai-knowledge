---
title: "LLM"
order: 6
updated: 2026-03-02
---

## problem

**LLM的问题**

1. <strong>幻觉问题：</strong>大模型的底层原理是基于概率，在没有答案的情况下经常会胡说八道，提供虚假信息。
2. <strong>时效性问题：</strong>规模越大（参数越多、tokens 越多），大模型训练的成本越高。类似 ChatGPT3.5，起初训练数据是截止到 2021 年的，对于之后的事情就不知道了。而且对于一些高时效性的事情，大模型更加无能为力，比如帮我看看今天晚上有什么电影值得去看？这种任务是需要去淘票票、猫眼等网站先去获取最新电影信息的，大模型本身无法完成这个任务。
3. <strong>数据安全：</strong>OpenAI 已经遭到过几次隐私数据的投诉，而对于企业来说，把自己的经营数据、合同文件等机密文件和数据上传到互联网上的大模型，存在数据泄露风险。既要保证安全，又要借助 AI 能力，那么最好的方式就是把数据全部放在本地，企业数据的业务计算全部在本地完成。而在线的大模型仅仅完成一个归纳的功能，甚至，LLM 都可以完全本地化部署。

## Tokenizer

- Byte-level Byte-Pair Encoding (BBPE) algorithm

## Scaling Laws

## Multi-Token Prediction

https://zhuanlan.zhihu.com/p/18056041194

## LLM training framework

### HAI-LLM

HAI-LLM: an efficient and light-weight training framework

- multiple parallelism strategies

  - including tensor parallelism
  - ZeRO data parallelism
  - PipeDream pipeline parallelism
  - expert parallelism by combining data and tensor parallelism.

## irrecoverable loss spikes &  rollbacks

### Irrecoverable Loss Spikes

1. **定义**：  
Irrecoverable loss spikes 是指在大模型训练过程中，损失函数（loss）突然出现剧烈上升的情况，且这种上升是不可恢复的。换句话说，一旦发生这种尖峰，模型的损失值可能再也无法下降到尖峰之前的水平，导致训练过程失败。
2. **原因**：

   - **[Adam优化器问题](/llm-vlm/Open Source/DeepSeek/Adam优化器问题)**：常用的 Adam 优化器在大规模模型训练中容易引发梯度不独立的问题，导致更新参数进入不稳定状态。
   - **浅层参数问题**：模型的浅层参数可能长时间未更新，导致梯度变化的独立性被破坏，从而引发损失函数的剧烈波动。
   - **Batch大小问题**：过大的 batch size 可能导致梯度更新过于平稳，进而引发损失函数的尖峰。
3. **影响**：  
Irrecoverable loss spikes 会导致模型无法收敛，训练过程被迫中断。

### Rollbacks

1. **定义**：  
Rollbacks 是一种应对 loss spikes 的策略，即当检测到损失函数出现尖峰时，回退到之前保存的检查点（checkpoint），并尝试重新开始训练。
2. **作用**：  
Rollbacks 的目的是避免因不可恢复的损失尖峰导致的训练失败。通过回退到较早的状态，模型可以尝试避开导致尖峰的训练样本或参数更新。
3. **局限性**：  
尽管 rollbacks 可以在一定程度上缓解问题，但这种方法成本较高，且无法从根本上解决损失尖峰的成因。

- **解决方法**

为了减少 irrecoverable loss spikes 的发生，常见的方法包括：

- **调整优化器参数**：例如减小学习率或调整优化器中的超参数（如 Adam 中的 ε）。
- **更换训练样本**：通过改变训练数据的分布来降低梯度变化的相关性。
- **监控和早期干预**：及时检测损失尖峰并采取措施，例如动态调整学习率。

## LLM Model

### **[LLaMA](/llm-vlm/Open Source/LLaMA)**

### [DeepSeek](/llm-vlm/Open Source/DeepSeek)

## **Long Context Extension**

### [YaRN](https://arxiv.org/pdf/2309.00071)

**线性内插会改变旋转向量转动的幅度，原来距离较远的q,k点积由于旋转幅度变小，他们的点积结果会增大**，进而**导致Softmax操作过于“锐化”（趋向于0，1）**，使得注意力分布集中于少数位置，削弱模型对全局上下文的关注能力。 Yarn在 NTK-by-parts 基础上，引入注意力温度因子 t 来调整注意力分布：


$$\text{softmax}\left( \frac{q_m^T k_n}{t \sqrt{|D|}} \right), \quad \sqrt{\frac{1}{t}} = 0.1 \ln(s) + 1$$


优点：

1. 超低训练成本（0.1%预训练数据）。
2. 几乎兼容目前所有主流的Transformer实现。
3. 性能优越，无论是否微调均能在128k上下文中表现出色。

## Evaluation Benchmarks

### Language Modeling

### Language Understanding and Reasoning

### Reading Comprehension


### Code Generation

### Closed-Book Question Answering

## LLM detail

### LLM输出不一样原因

解码方式使得LLM输出多样

1. Beam Search


1.
