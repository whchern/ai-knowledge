---
title: "MOE"
order: 3
updated: 2025-08-13
---

## MOE 通用代码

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


## **LOAD BALANCE**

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


$N$:number of expert

$T$: number of token

$K$：top k

当最优的时候，专家被每个token选择的概率一样，此时$f_i = 1$，$P_i=1$

It interferes with language modeling training as an additional regularization term.

- **AUXILIARY-LOSS-FREE LOAD BALANCING STRATEGY**

![](/assets/Q9Mxb0NvUoNm7ixCns0c88hmnHg.png)

在每个训练步骤结束的时候，如果某个专家过载，则按照某一特定比例减少其偏置量；如果某个专家负载不足，则相应的按照同一比例增加其偏置量。


$$g_{i,t}' = \begin{cases} s_{i,t}, & \text{if } s_{i,t} + b_i \in \text{Topk}(\{s_{j,t} + b_j \mid 1 \leq j \leq N_r\}, K_r), \\0, & \text{otherwise}.\end{cases} \,\,\,\,\,\,\,\,\,\,\,\, (3)$$
