---
title: "Natural Language Processing"
order: 7
updated: 2026-04-10
---

## Prefix LM & Causal LM

### Prefix LM

Prefix LM，即前缀语言模型，Prefix LM其实是Encoder-Decoder模型的变体：

1. 在标准的Encoder-Decoder模型中，Encoder和Decoder各自使用一个独立的Transformer；
2. 在Prefix LM，Encoder和Decoder则共享了同一个Transformer结构，在Transformer内部通过Attention Mask机制来实现。

与标准Encoder-Decoder类似，Prefix LM在Encoder部分采用**Auto Encoding(AE-自编码)模式**，即前缀序列中任意两个token都相互可见，而Decoder部分采用**Auto Regressive(AR-自回归)模式**，即待生成的token可以看到Encoder侧所有token(包括上下文)和Decoder侧已经生成的token，但不能看未来尚未产生的token。

- Prefix（前缀）：双向注意力（可看到全部前缀 token）。
- Generation（生成部分）：因果注意力（仅能看到前缀 + 已生成的 token）。

![](/assets/JXNIbPXKNo0Mtqxy35pcF5fLn0c.png)

Prefix LM的代表模型有UniLM、T5、GLM。

### Causal LM

Causal LM是因果语言模型，目前流行地大多数模型都是这种结构。Causal LM只涉及到Encoder-Decoder中的Decoder部分，采用Auto Regressive模式，根据历史的token来预测下一个token，也是在Attention Mask这里做的手脚。

![](/assets/AbWJbPwD0oGOp1xKPVQc69swnlf.png)

Reference:

[Unified Language Model Pre-training for  Natural Language Understanding and Generation](https://arxiv.org/pdf/1905.03197)

[Exploring the Limits of Transfer Learning with a Unified  Text-to-Text Transformer](https://arxiv.org/pdf/1910.10683v4)

## [LSH](/context-engineering/RAG/LSH)

## MOE

### MOE 通用代码

```Python
import torch
import torch.nn as nn
import torch.nn.functional as F

class Linear(nn.Module):
    def __init__(self, in_features, out_features):
        super(Linear, self).__init__()
        self.fc = nn.Linear(in_features, out_features)
    
    def forward(self, x):
        return self.fc(x)
    
class MoELayer(nn.Module):
    def __init__(self, num_experts, in_features, out_features):
        super(MoELayer, self).__init__()
        self.num_experts = num_experts
        self.experts = nn.ModuleList([Linear(in_features, out_features) for _ in range(num_experts)])
        self.gate = nn.Linear(in_features, num_experts)
    
    def forward(self, x):
        gate_score = F.softmax(self.gate(x), dim=-1) #(batch, num_experts)
        expert_outputs = torch.stack([expert(x) for expert in self.experts], dim=1) #(batch, num_experts, out_feature)
        output = torch.bmm(gate_score.unsqueeze(1), expert_outputs).squeeze(1) 
        # torch.bmm()计算两个tensor的矩阵乘法 上面是(batch, num_experts, 1)*(batch, num_experts, out_feature)
        return output

input_size = 5
output_size = 3
num_experts = 4
batch_size = 10

model = MoELayer(num_experts, input_size, output_size)
demo = torch.randn(batch_size, input_size)
output = model(demo)
print(output.shape)  # 输出: torch.Size([10, 3])
```


$$\begin{aligned}\mathbf{h}_t &= \mathbf{u}_t + \sum_{i=1}^{N} g_{i,t} \, \text{FFN}_i(\mathbf{u}_t), \\g_{i,t} &= \begin{cases} s_{i,t}, & s_{i,t} \in \text{Topk}(\{s_{j,t} \mid 1 \leq j \leq N\}, K), \\0, & \text{otherwise},\end{cases} \\s_{i,t} &= G(\mathbf{u}_t^T \mathbf{e}_i).\end{aligned}$$


### **LOAD BALANCE**

MoE模型经常面临负载不均衡的问题，例如多个token指派到同一个专家处理。而这种问题在训练当中则会逐渐恶化。因为随着输入训练数据的增加，经常被选择的专家将会得到更多参数更新的机会，从而生成更好的回答，继而更倾向于被选择。事实上，在具体的训练和推理过程中，MoE的参数是稀疏的，因为只有实际被激活的专家会进行参数的更新或者推理。另外分布式训练负载不均衡会加剧计算瓶颈。

- **针对负载不均的问题，传统的思路一般是在门控中添加噪声:**

1. 添加一些噪声  
$H(x)_i = (x \cdot W_g)_i + \text{StandardNormal}() \cdot \text{Softplus}((x \cdot W_{\text{noise}})_i)$
2. 选择保留前 K 个值


$$\text{KeepTopK}(v, k)_i = \begin{cases} v_i & \text{if } v_i \text{ is in the top } k \text{ elements of } v, \\-\infty & \text{otherwise}.\end{cases}$$


1. 应用 Softmax 函数  
$G(x) = \text{Softmax}(\text{KeepTopK}(H(x), k))$

- **AUXILIARY LOSS FOR LOAD BALANCE**


$$\begin{aligned}\mathcal{L}_{\text{Balance}} &= \alpha \sum_{i=1}^{N} f_i P_i, \\f_i &= \frac{N}{KT} \sum_{t=1}^{T} \mathbf{1}(\text{Token } t \text{ selects Expert } i), \\P_i &= \frac{1}{T} \sum_{t=1}^{T} s_{i,t}.\end{aligned}$$


It interferes with language modeling training as an additional regularization term.

- **AUXILIARY-LOSS-FREE LOAD BALANCING STRATEGY**

![](/assets/GTXobvf3JoU9sFx5s3sc7sLenLb.png)

在每个训练步骤结束的时候，如果某个专家过载，则按照某一特定比例减少其偏置量；如果某个专家负载不足，则相应的按照同一比例增加其偏置量。


$$g_{i,t}' = \begin{cases} s_{i,t}, & \text{if } s_{i,t} + b_i \in \text{Topk}(\{s_{j,t} + b_j \mid 1 \leq j \leq N_r\}, K_r), \\0, & \text{otherwise}.\end{cases} \,\,\,\,\,\,\,\,\,\,\,\, (3)$$
