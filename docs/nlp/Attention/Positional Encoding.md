---
title: "Positional Encoding"
order: 0
updated: 2025-08-12
---

RNN的结构包含了序列的时序信息，而Transformer却完全把时序信息给丢掉了，比如“他欠我100万”，和“我欠他100万”，两者的意思千差万别，因此，Transformer的位置编码(Positional Encoding)被用于解决时序位置的问题。

位置编码通用公式：


$$f_W'(x_m, m, \theta_d) = f_W(x_m, g(m), h(\theta_d))$$


- $x_m$是输入向量。
- $m$是位置索引。
- $\theta_d$ 是频率参数。
- $g(m)$ 和 $h(\theta_d)$ 是可调函数，分别描述位置和频率的变换逻辑。

**位置编码的一个反复出现的限制是无法泛化训练期间看到的上下文窗口。 换言之，位置编码很难直接扩展自己训练时规定的上下文窗口。**


位置编码的主要作用是让注意力权重（即 Q 和 K 的相似度）体现相对或绝对位置信息。
**位置编码融入 Q 和 K 后，点积计算的注意力分数会编码位置信息**，进而调整权重。
**Value (V) 不参与位置编码的计算**，它只是在注意力权重下被加权求和，携带的是内容信息。


## 绝对位置编码

一般来说，绝对位置编码会加到输入中：在输入的第$k$个向量$x_k$中加入位置向量$p_k$变为$x_k+p_k$，其中$p_k$只依赖于位置编号$k$。

1. **直接给每个向量分配一个数字，比如1到1000之间。**
2. **用one-hot编码表示位置。**
3. **通过可学习的Positional Embedding来编码位置信息，这种方案直接对不同的位置随机初始化一个postion embedding，然后与word embedding相加后输入模型。**

2，3**方法不具备外推的性质。长度在预设定好之后就被固定了。**

### 正弦编码 (sinusoidal PE)


$$f_W(x_m, g(m), h(\theta_d)) = W(x_m + \text{PE}_m)$$


- $x_m$: 输入向量。
- $PE_m$: 位置编码，具体由 sin 和 cos 构成，基于$g(m)$和$h(\theta_d)$计算：


$$\text{PE}_m[2d] = \sin(m \cdot h(\theta_d)), \quad \text{PE}_m[2d + 1] = \cos(m \cdot h(\theta_d))$$


- $W$: 线性投影矩阵，用于变换向量。

#### 编码实现


$$PE_{(pos,2i+1)}=cos \left(\frac{pos}{10000^{\frac{2i}{d_{model}}}}\right)\\PE_{(pos,2i)}=sin\left(\frac{pos}{10000^{\frac{2i}{d_{model}}}}\right)$$


pos相当于是每个token在整个序列中的位置，取值0, 1, 2, 3...(由序列长度决定，例如10，100)，$d_{model}$代表位置向量的维度(或为词embedding的维度，transformer论文中设置的512维) 。$i$是embedding向量（特征分量）的位置下标对2求商并取整(可用双斜杠$//$表示整数除法，即求商并取整)，它的取值范围是$^{[0,...,\frac{d_{model}}2]}$。

- $2i$是指向量维度中的偶数维，用sin函数计算。
- $2i+1$是向量维度中的奇数维，用cos函数计算。
- 这意味着每一个词向量的feature分量由不同的函数表示，每一个函数上的采点代表一个token在该特征上的位置编码。
- 使用理由是：由于$sin(α+β)=sinαcosβ+cosαsinβ$以及$cos(α+β)=cosαcosβ−sinαsinβ$，这表明位置$α+β$的向量可以表示成位置$α$和位置$β$的向量组合，这提供了表达相对位置信息的可能性。

![](/assets/nlp/Attention/Positional Encoding/01.png)

- **标准位置编码的示例：**

![](/assets/nlp/Attention/Positional Encoding/02.png)

假设编码短语“我爱你”，词向量维度为512，则位置编码为：


$$PE_{0}=[sin(\frac{0}{10000^{\frac{0}{512}}}),cos(\frac{0}{10000^{\frac{0}{512}}}),sin(\frac{0}{10000^{\frac{2}{512}}}),cos(\frac{0}{10000^{\frac{2}{512}}}),sin(\frac{0}{10000^{\frac{4}{512}}}),cos(\frac{0}{10000^{\frac{4}{512}}}),...,sin(\frac{0}{10000^{\frac{510}{512}}}),cos(\frac{0}{10000^{\frac{510}{512}}})]$$


$$PE_{1}=[sin(\frac{1}{10000^{\frac{0}{512}}}),cos(\frac{1}{10000^{\frac{0}{512}}}),sin(\frac{1}{10000^{\frac{2}{512}}}),cos(\frac{1}{10000^{\frac{2}{512}}}),sin(\frac{1}{10000^{\frac{4}{512}}}),cos(\frac{1}{10000^{\frac{4}{512}}}),...,sin(\frac{1}{10000^{\frac{510}{512}}}),cos(\frac{1}{10000^{\frac{510}{512}}})]$$


$$PE_{2}=[sin(\frac{2}{10000^{\frac{0}{512}}}),cos(\frac{2}{10000^{\frac{0}{512}}}),sin(\frac{2}{10000^{\frac{2}{512}}}),cos(\frac{2}{10000^{\frac{2}{512}}}),sin(\frac{2}{10000^{\frac{4}{512}}}),cos(\frac{2}{10000^{\frac{4}{512}}}),...,sin(\frac{2}{10000^{\frac{510}{512}}}),cos(\frac{2}{10000^{\frac{510}{512}}})]$$


绝对位置编码采用的是词向量与PE相加，然后再做线性变换的方式。公式如下：


$$\boldsymbol{q}_t=(\boldsymbol{x}_t+\boldsymbol{p}_t)\boldsymbol{W}_Q$$


![](/assets/nlp/Attention/Positional Encoding/03.png)

```Python
###位置编码的实现，调用父类nn.Module的构造函数###
class PositionalEncoding(nn.Module):
    def __init__(self, d_model, dropout, max_len=5000):
        super(PositionalEncoding, self).__init__()  
        self.dropout = nn.Dropout(p=dropout)  # 初始化dropout层
        
        # 计算位置编码并将其存储在pe张量中
        pe = torch.zeros(max_len, d_model)                # 创建一个max_len x d_model的全零张量
        position = torch.arange(0, max_len).unsqueeze(1)  # 生成0到max_len-1的整数序列，并添加一个维度
        # 计算div_term，用于缩放不同位置的正弦和余弦函数
        div_term = torch.exp(torch.arange(0, d_model, 2) *
                             -(math.log(10000.0) / d_model))
        # 使用指数和对数运算的原因是为了确保数值稳定性和计算效率
        # 使用正弦和余弦函数生成位置编码，对于d_model的偶数索引，使用正弦函数；对于奇数索引，使用余弦函数。
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0)                  # 在第一个维度添加一个维度，以便进行批处理
        self.register_buffer('pe', pe)        # 将位置编码张量注册为缓冲区，以便在不同设备之间传输模型时保持其状态
        
    # 定义前向传播函数
    def forward(self, x):
        # 将输入x与对应的位置编码相加
        x = x + Variable(self.pe[:, :x.size(1)], 
                         requires_grad=False)
        # 应用dropout层并返回结果
        return self.dropout(x)
```

####  相对位置表达能力

Sinusoidal可以学习到相对位置，对于固定位置距离的$k$，$PE(i+k)$可以表示成$PE(i)$的线性函数：


$$\begin{aligned} & PE\left(t,2i\right)=sin\left(t\times w_{2i}\right)\\ & PE\left(t,2i+1\right)=cos\left(t\times w_{2i}\right)\\ & w_{2i}=1/10000^{2i/d}\\ PE\left(t+k,2i\right) & =sin\left(t\times w_{2i}+k\times w_{2i}\right)\\ & =sin\left(t\times w_{2i}\right)cos\left(k\times w_{2i}\right)+cos\left(t\times w_{2i}\right)sin\left(k\times w_{2i}\right)\\ & =PE\left(t,2i\right)PE\left(k,2i+1\right)+PE\left(t,2i+1\right)PE\left(k,2i\right)\\ & =PE\left(t,2i\right)u+PE\left(t,2i+1\right)v\\ PE\left(t+k,2i+1\right) & |=cos\left(t\times w_{2i}+k\times w_{2i}\right)\\ & =cos\left(t\times w_{2i}\right)cos\left(k\times w_{2i}\right)-sin\left(t\times w_{2i}\right)sin\left(kw_{2i}\right)\\ & =PE\left(t,2i+1\right)PE\left(k,2i+1\right)-PE\left(t,2i\right)PE\left(k,2i\right)\\ & =PE\left(t,2i+1\right)u-PE\left(t,2i\right)v\end{aligned}$$


#### 内积只和相对位置 k 有关


$$\begin{aligned}PE\left(t\right)PE\left(t+k\right)& =\sum_{i=0}^{d/2-1}PE\left(t,2i\right)PE\left(t+k,2i\right)+\sum_{i=0}^{d/2-1}PE\left(t,2i+1\right)PE\left(t+k,2i+1\right) \\&=\sum_{i=0}^{d/2-1}sin\left(t*w_{2i}\right)sin\left[(t+k)*w_{2i}\right]+\sum_{i=0}^{d/2-1}cos\left(t*w_{2i}\right)cos\left[(t+k)*w_{2i}\right] \\&=\sum_{i=0}^{d/2-1}cos (k*w_{2i})\end{aligned}$$


**随着k的增加，位置向量的内积结果会逐渐降低，即会存在远程衰减。**

#### 问题

- **选择参数**$base=10000$<strong>原因：</strong>随着base的变大，周期会明显变长。**Transformer选择比较大的$base=10000$**，**是为了能更好的区分开每个位置。**

  1. 这里可以从sin/cos的周期性角度进行分析。分析周期可以发现，维度i的周期为$T=base^{(i/d_{model})}\times 2\pi$ ,其中$0<=i<d$，因此周期T的范围是 $T\in[2\pi,base*2\pi]$ 。固定$d_{model}$为$100$，维度$i=10$,绘制不同base下的position embedding,如下图所示：
  
     ![](/assets/nlp/Attention/Positional Encoding/04.png)

  > <strong>周期大能更好区分位置：</strong>base越大，周期越大。而周期越大，在position从0\~100范围内，只覆盖了不到半个周期，这使得重复值少；而周期小的，覆盖了多个周期，就导致不同位置有大量重复的值。
- <strong>外推性欠缺：</strong>似乎Sinusoidal只和相对位置有关。但是实际的Attention计算中还需要与attention的权重$W$相乘，即 $PE_t^T\boldsymbol{W}_q^T\boldsymbol{W}_kPE_{t+k}$，这时候内积的结果就不能反映相对距离。

![](/assets/nlp/Attention/Positional Encoding/05.png)

## 相对位置编码

### 旋转位置编码RoPE

理想情况下，一个好的位置编码应该满足以下条件：

- **每个位置输出一个唯一的编码。**
- **具备良好的外推性。**
- **任何位置之间的相对距离在不同长度的句子中应该是一致的。**

RoPE公式：


$$f_W(x_m, m, \theta_d) = \begin{bmatrix}\cos(m \theta_d) & -\sin(m \theta_d) \\\sin(m \theta_d) & \cos(m \theta_d)\end{bmatrix}W x_m$$


其中：

- $x_m$ 是输入向量。
- $m$ 是输入向量的位置索引。
- $\theta_d$ 是频率参数，定义为 $\theta_d = b^{-2d/D}$。
- $W$ 是映射矩阵，将输入向量投影到高维空间。

#### 编码实现

所谓旋转位置编码，其在位置编码上删除了绝对位置嵌入，而在网络的每一层增加了[旋转位置嵌入(RoPE)](https://kexue.fm/archives/8265)，其思想是采用绝对位置编码的形式实现相对位置编码，且RoPE主要借助了复数的思想。**RoPE编码不是作用在embedding的输入层，而是作用在与Attention的计算中。**

RoPE通过下述运算来给$q$，$\boldsymbol{k}$添加绝对位置信息：


$$\tilde{\boldsymbol{q}}_m=\boldsymbol{f}(\boldsymbol{q},m),\quad\tilde{\boldsymbol{k}}_n=\boldsymbol{f}(\boldsymbol{k},n)$$


分别为$q$，$\boldsymbol{k}$设计操作$f(\cdot,m)$，$\boldsymbol{f}(\cdot,n)$，使得经过该操作后，$\tilde{q}_m$，$\tilde{\boldsymbol{k}}_n$就带有了位置$m$，$n$的绝对位置信息。Attention的核心运算是内积，所以RoPE希望**内积的结果带有相对位置信息**，因此假设存在恒等关系：


$$\langle\boldsymbol{f}(\boldsymbol{q},m),\boldsymbol{f}(\boldsymbol{k},n)\rangle=g(\boldsymbol{q},\boldsymbol{k},m-n)$$


并设$\boldsymbol{f}(\boldsymbol{q},0)=\boldsymbol{q}$和$\boldsymbol{f}(\boldsymbol{k},0)=\boldsymbol{k}$。

若在词嵌入向量的维度是两维$d=2$：


$$\begin{aligned}&f_q(\boldsymbol{x}_m,m)=\left(\boldsymbol{W}_q\boldsymbol{x}_m\right)e^{im\theta}\\&f_k(\boldsymbol{x}_n,n)=(\boldsymbol{W}_k\boldsymbol{x}_n)e^{in\theta}\\&g(\boldsymbol{x}_m,\boldsymbol{x}_n,m-n)=\mathrm{Re}\left[(\boldsymbol{W}_q\boldsymbol{x}_m)(\boldsymbol{W}_k\boldsymbol{x}_n)^*e^{i(m-n)\theta}\right]\end{aligned}$$


$Re$为实部。以上等式[推导](https://blog.csdn.net/v_JULY_v/article/details/134085503)。

进一步地，$f_q$可以表示成下面的式子：


$$\begin{aligned}f_{q}\left(\boldsymbol{x}_{m},m\right)& \left.=\left(\begin{array}{cc}\cos m\theta&-\sin m\theta\\\sin m\theta&\cos m\theta\end{array}\right.\right)\left(\begin{array}{cc}W_q^{(1,1)}&W_q^{(1,2)}\\W_q^{(2,1)}&W_q^{(2,2)}\end{array}\right)\left(\begin{array}{c}x_m^{(1)}\\x_m^{(2)}\end{array}\right) \\&=\begin{pmatrix}\cos m\theta&-\sin m\theta\\\sin m\theta&\cos m\theta\end{pmatrix}\begin{pmatrix}q_m^{(1)}\\q_m^{(2)}\end{pmatrix} \\&\left.=\boldsymbol{R}_{\Theta,m}^d\left(\begin{array}{c}q_m^{(1)}\\q_m^{(2)}\end{array}\right.\right)\end{aligned}$$


对于$d>2$：


$$\begin{gathered}\boldsymbol{R}_{\Theta,m}^d=\underbrace{\begin{pmatrix}\cos m\theta_0&-\sin m\theta_0&0&0&\cdots&0&0\\\sin m\theta_0&\cos m\theta_0&0&0&\cdots&0&0\\0&0&\cos m\theta_1&-\sin m\theta_1&\cdots&0&0\\0&0&\sin m\theta_1&\cos m\theta_1&\cdots&0&0\\\vdots&\vdots&\vdots&\vdots&\ddots&\vdots&\vdots\\0&0&0&0&\cdots&\cos m\theta_{D/2-1}&-\sin m\theta_{D/2-1}\\0&0&0&0&\cdots&\sin m\theta_{D/2-1}&\cos m\theta_{D/2-1}\end{pmatrix}}_{\boldsymbol{W}_n}\\\Theta=\left\{\theta_d=10000^{-2d/D},d\in[0,1,\ldots,D/2-1]\right\}\end{gathered}$$


由于矩阵的稀疏性，会造成计算上的浪费，所以在计算时采用逐位相乘再相加的方式进行：


$$\begin{bmatrix}q_0\\q_1\\q_2\\q_3\\\vdots\\q_{D-2}\\q_{D-1}\end{bmatrix}\otimes\begin{bmatrix}\cos m\theta_0\\\cos m\theta_0\\\cos m\theta_1\\\cos m\theta_1\\\vdots\\\cos m\theta_{D/2-1}\\\cos m\theta_{D/2-1}\end{bmatrix}+\begin{bmatrix}-q_1\\q_0\\-q_3\\q_2\\\vdots\\-q_{D-1}\\q_{D-2}\end{bmatrix}\otimes\begin{bmatrix}\sin m\theta_0\\\sin m\theta_0\\\sin m\theta_1\\\sin m\theta_1\\\vdots\\\sin m\theta_{D/2-1}\\\end{bmatrix}$$


- **也就是说$m$对应于不同的token，$\theta_i$对应于嵌入词向量的特征维度。本质是将 embedding 中的每两维一组去旋转**$m\theta_i$**度：**

![](/assets/nlp/Attention/Positional Encoding/06.png)

```Python
import torch
import torch.nn as nn
import torch.nn.functional as F
import math

def sinusoidal_position_embedding(batch_size, nums_head, max_len, output_dim, device):
    # (max_len, 1)
    position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(-1)
    # (output_dim//2)
    # 即公式里的i, i的范围是 [0,d/2]
    ids = torch.arange(0, output_dim // 2, dtype=torch.float)  
    theta = torch.pow(10000, -2 * ids / output_dim)
    # (max_len, output_dim//2)
    # 即公式里的：pos / (10000^(2i/d))
    embeddings = position * theta 
    # (max_len, output_dim//2, 2)
    embeddings = torch.stack([torch.sin(embeddings), torch.cos(embeddings)], dim=-1)
    # (bs, head, max_len, output_dim//2, 2)
    # 在bs维度重复，其他维度都是1不重复
    embeddings = embeddings.repeat((batch_size, nums_head, *([1] * len(embeddings.shape))))  
    # (bs, head, max_len, output_dim)
    # reshape后就是：偶数sin, 奇数cos
    embeddings = torch.reshape(embeddings, (batch_size, nums_head, max_len, output_dim))
    embeddings = embeddings.to(device)
    return embeddings
    
def RoPE(q, k):
    # q,k: (bs, head, max_len, output_dim)
    batch_size = q.shape[0]
    nums_head = q.shape[1]
    max_len = q.shape[2]
    output_dim = q.shape[-1]
 
    # (bs, head, max_len, output_dim)
    pos_emb = sinusoidal_position_embedding(batch_size, nums_head, max_len, output_dim, q.device)
 
 
    # cos_pos,sin_pos: (bs, head, max_len, output_dim)
    # 看rope公式可知，相邻cos，sin之间是相同的，所以复制一遍。如(1,2,3)变成(1,1,2,2,3,3)
    cos_pos = pos_emb[...,  1::2].repeat_interleave(2, dim=-1)  # 将奇数列信息抽取出来也就是cos 拿出来并复制
    sin_pos = pos_emb[..., ::2].repeat_interleave(2, dim=-1)  # 将偶数列信息抽取出来也就是sin 拿出来并复制
 
    # q,k: (bs, head, max_len, output_dim)
    q2 = torch.stack([-q[..., 1::2], q[..., ::2]], dim=-1)
    q2 = q2.reshape(q.shape)  # reshape后就是正负交替了
 
    # 更新qw, *对应位置相乘
    q = q * cos_pos + q2 * sin_pos
 
    k2 = torch.stack([-k[..., 1::2], k[..., ::2]], dim=-1)
    k2 = k2.reshape(k.shape)
    # 更新kw, *对应位置相乘
    k = k * cos_pos + k2 * sin_pos
 
    return q, k
  
 def attention(q, k, v, mask=None, dropout=None, use_RoPE=True):
    # q.shape: (bs, head, seq_len, dk)
    # k.shape: (bs, head, seq_len, dk)
    # v.shape: (bs, head, seq_len, dk)
 
    if use_RoPE:
        # 使用RoPE进行位置编码
        q, k = RoPE(q, k)
 
    d_k = k.size()[-1]
 
    # 计算注意力权重
    # (bs, head, seq_len, seq_len)
    att_logits = torch.matmul(q, k.transpose(-2, -1))  
    att_logits /= math.sqrt(d_k)
 
    if mask is not None:
        # 对权重进行mask，将为0的部分设为负无穷大
        att_scores = att_logits.masked_fill(mask == 0, -1e-9)  
 
    # 对权重进行softmax归一化
    # (bs, head, seq_len, seq_len)
    att_scores = F.softmax(att_logits, dim=-1)  
 
    if dropout is not None:
        # 对权重进行dropout
        att_scores = dropout(att_scores)
 
    # 注意力权重与值的加权求和
    # (bs, head, seq_len, seq_len) * (bs, head, seq_len, dk) = (bs, head, seq_len, dk)
    return torch.matmul(att_scores, v), att_scores
 
 
if __name__ == '__main__':
    # (bs, head, seq_len, dk)
    q = torch.randn((8, 12, 10, 32))
    k = torch.randn((8, 12, 10, 32))
    v = torch.randn((8, 12, 10, 32))
 
    # 进行注意力计算
    res, att_scores = attention(q, k, v, mask=None, dropout=None, use_RoPE=True)
 
    # 输出结果的形状
    # (bs, head, seq_len, dk),  (bs, head, seq_len, seq_len)
    print(res.shape, att_scores.shape)
```

#### LLaMA版的实现

```Python
# 预计算频率和复数的函数
def precompute_freqs_cis(dim: int, end: int, theta: float = 10000.0):
    freqs = 1.0 / (theta ** (torch.arange(0, dim, 2)[: (dim // 2)].float() / dim))    # 计算频率
    t = torch.arange(end, device=freqs.device)    # 根据结束位置生成序列
    freqs = torch.outer(t, freqs).float()    # 计算外积得到新的频率
    freqs_cis = torch.polar(torch.ones_like(freqs), freqs)    # 计算复数
    return freqs_cis    # 返回复数

# 重塑的函数
def reshape_for_broadcast(freqs_cis: torch.Tensor, x: torch.Tensor):
    ndim = x.ndim    # 获取输入张量的维度
    assert 0 <= 1 < ndim    # 检查维度的合理性
    assert freqs_cis.shape == (x.shape[1], x.shape[-1])    # 检查复数的形状
    shape = [d if i == 1 or i == ndim - 1 else 1 for i, d in enumerate(x.shape)]    # 计算新的形状
    return freqs_cis.view(*shape)    # 重塑复数的形状并返回

# 应用旋转嵌入的函数
def apply_rotary_emb(xq: torch.Tensor,
                    xk: torch.Tensor,
                    freqs_cis: torch.Tensor,) -> Tuple[torch.Tensor, torch.Tensor]:
    xq_ = torch.view_as_complex(xq.float().reshape(*xq.shape[:-1], -1, 2))    # 将xq视为复数
    xk_ = torch.view_as_complex(xk.float().reshape(*xk.shape[:-1], -1, 2))    # 将xk视为复数
    freqs_cis = reshape_for_broadcast(freqs_cis, xq_)    # 重塑复数的形状
    xq_out = torch.view_as_real(xq_ * freqs_cis).flatten(3)    # 计算xq的输出
    xk_out = torch.view_as_real(xk_ * freqs_cis).flatten(3)    # 计算xk的输出
    return xq_out.type_as(xq), xk_out.type_as(xk)    # 返回xq和xk的输出
    
 # 对Query和Key应用旋转嵌入
xq, xk = apply_rotary_emb(xq, xk, freqs_cis=freqs_cis)
```

#### **位置n的旋转位置编码（RoPE），本质上就是数字n的β进制编码。**

一个10进制的数字$n$，我们想要求它的$β$进制表示的（从右往左数）第$m$位数字，方法是：


$$\lfloor\frac{n}{\beta^{m-1}}\rfloor\bmod\beta$$


也就是先除以$\beta^{m-1}$次方，然后求模 (余数)。然后再来回忆RoPE，它的构造基础是Sinusoidal位置编码，可以改写为：


$$\begin{aligned}&\boldsymbol{p}_{n}=\begin{bmatrix}\cos\left(\theta_1\right),\sin\left(\theta_1\right),\cos\left(\theta_2\right),\sin\left(\theta_2\right),\ldots,\cos\left(\theta_{D/2}\right),\sin\left(\theta_{D/2}\right)\end{bmatrix}\\&\theta_{m}=\frac n{\beta^{m-1}},\quad\beta=10000^{2/D},\quad m\geq 1 \end{aligned}$$


对比上述公式，两者都有相同的$\frac n{\beta^{m-1}}$，并且mod，cos，sin都是周期函数。所以， 除掉取整函数这个无关紧要的差异外，RoPE/Sinusoidal位置编码类比为位置$n$的$\beta$进制编码。

- 位置线性内插就是将$n$换成$\frac{n}{k}$，其中$k$是要扩大的倍数，这就是2.2.3的Positional Interpolation。
- 进制转换，就是要扩大$k$倍表示范围，那么原本的$β$进制至少要扩大成$\beta\left(k^{2/D}\right)$，或者等价地原来的底数$10000$换成$10000k$，这就是NTK-aware Scaled RoPE。
- **假设要扩大k倍范围表示，根据NTK-Aware Scaled RoPE，高频外推、低频内插。**

上述公式最低频是$\frac{n}{\beta^{D/2-1}}$，此时$m=D/2$，引入参数$\lambda$变为$\frac n{\left(\beta\lambda\right)^{D/2-1}}$，让他与内插一致，即：


$$\frac{n}{(\lambda\beta)^{D/2-1}}=\frac{n/k}{\left(\beta\right)^{D/2-1}}$$


那么得到$\lambda=k^{2/(D-2)}=\sqrt[(D-2)/2]{k}$。至于最高频是$\frac n1$项，此时$m=1$，周期为$2\pi$，引入$\lambda$变为$\frac n{\lambda}$，由于$D$很大$\lambda\to1$，所以它还是接近于初始值$\frac n1$ ，等价于外推。从这里看频率的上界在最初就已经被固定，能否外推取决于编码时候预留给外推的取值空间。

#### 频率参数$θ_d$


$$θ_d=b^{−2d/D}$$


这里：

- $b$是一个固定的基数（通常取 b=10000）。
- $D$是隐藏层的维度数。
- $d$表示隐藏层的某一具体维度。

频率参数$θ_d$决定了每个维度的旋转速度：对于低维度（即$d$值较小的维度），$θ_d=b^{−2d/D}$更接近于1。

对于高维度（即$d$值较大的维度），$θ_d$会迅速衰减到接近 0。

旋转角度$m\cdot θ_d$决定了频率，

- **当$θ_d$接近 1（低维度），$m\cdot θ_d$的变化较大，旋转更快。**

  - 角度差大 → 向量方向变化明显
  - 模型容易区分“第 *m* 个词”和“第 *m*+1 个词”
  - → **对位置敏感，适合建模局部顺序、语法结构、词性等细节**
- **当 $θ_d$接近 0（高维度），$m\cdot θ_d$的变化较小，旋转更慢。**

  - 角度差小 → 向量方向变化缓慢
  - 相邻位置几乎看不出区别
  - 但**远距离位置（如 *m* 和 *m*+100 ）累积角度差 100*θd* 才变得显著**
  - → 更关注相对距离远近，适合建模语义连贯性、主题一致性等长程依赖

因此**低维度具有更快的旋转（对应局部细节捕捉）**，**高维度具有更慢的旋转（对应长距离依赖）**。这种设计巧妙地结合了长距离和短距离的信息编码能力。

尽管ROPE在预训练窗口范围内表现优异，其主要限制在于：

1. **频率不变性**：$θ_d$在预训练时被固定，无法适应更长的上下文长度。
2. **频率分布的刚性**：所有维度的频率分布固定，不支持动态调整，导致当序列长度超出预训练范围时，旋转编码出现混乱。

当上下文窗口从预训练的$L$扩展到$L′$时，相对位置$m−n$的值可能远超预期范围。此时，旋转频率无法捕捉新的位置信息，导致模型性能显著下降。

#### [二维位置编码](https://kexue.fm/archives/8397)

假设一个**图像**的patch的embedding是512维，位置是(x, y)，其中 x 表示Height方向Index，y 表示Width方向的Index，则512维embedding可以每四个一组。

![](/assets/nlp/Attention/Positional Encoding/07.png)

满足$\mathbf{R}_{x_1, y_1}^\top \mathbf{R}_{x_2, y_2} = \mathbf{R}_{x_2 - x_1, y_2 - y_1}$。**（下图中$y$对应的角度是否要与$x$统一有待确认）**

![](/assets/nlp/Attention/Positional Encoding/08.png)

#### 三维位置编码

三维的情况（**多模态**，Qwen2VL 中使用）其实和二维差不多，只不过 RoPE-3D 是每六个一组，对位置 $(x, y, z)$ 的 embedding 进行以下操作，假设 embedding 的维度为 512 维，分为 6 个一组：

- $x[0], x[1]$ 乘上下面的矩阵：


$$\begin{bmatrix}\cos(x\theta_0) & -\sin(x\theta_0) \\\sin(x\theta_0) & \cos(x\theta_0)\end{bmatrix}$$


- $x[2], x[3]$ 乘上下面的矩阵：


$$\begin{bmatrix}\cos(y\theta_0) & -\sin(y\theta_0) \\\sin(y\theta_0) & \cos(y\theta_0)\end{bmatrix}$$


- $x[4], x[5]$ 乘上下面的矩阵：


$$\begin{bmatrix}\cos(z\theta_0) & -\sin(z\theta_0) \\\sin(z\theta_0) & \cos(z\theta_0)\end{bmatrix}$$


### [位置插值](https://www.cnblogs.com/mudou/p/18309199#%E7%AC%AC%E4%BA%94%E9%83%A8%E5%88%86-longlora%E6%89%80%E7%94%A8%E7%9A%84shifted-sparse-attentions2-attn)

#### **进制表示**

假设有一个1000以内（不包含1000）的整数n要作为条件输入到模型中：

1. 最朴素的想法是直接作为一维浮点向量输入，但0～999这涉及到近千的跨度，对基于梯度的优化器来说并不容易优化得动。若缩放到0～1之间，则相邻的差距从1变成了0.001，模型和优化器都不容易分辨相邻的数字。
2. 进一步，对于一个整数，比如759，这是一个10进制的三位数，每位数字是0～9。将整数n以一个三维向量[a,b,c]来输入，a,b,c分别是n的百位、十位、个位。若想要进一步缩小数字的跨度，还可以进一步缩小进制的基数，如使用8进制、6进制甚至2进制，代价是进一步增加输入的维度。

#### **直接外推**

假设用三维10进制表示训练了模型，模型效果还不错。现需将n上限增加到2000以内：

若还是用10进制表示的向量输入到模型，那么此时的输入就是一个四维向量了。但原本的模型是针对三维向量设计和训练的，新增一个维度后，模型将无法处理。若提前预留好足够多的维度，训练阶段设为0，推理阶段直接改为其他数字，则为外推（Extrapolation）

![](/assets/nlp/Attention/Positional Encoding/09.png)

然而，训练阶段预留的维度一直是0，训练数据不充分，**直接进行外推通常会导致模型的性能严重下降**。

#### **线性内插**

内插(Interpolation)则是将2000以内压缩到1000以内

![](/assets/nlp/Attention/Positional Encoding/10.png)

1. 比如通过除以2，1749就变成了874.5，然后转为三维向量[8,7,4.5]输入到原来的模型中；
2. 从绝对数值来看，新的[7,4,9]实际上对应的是1498，是原本对应的2倍，映射方式不一致；  
从相对数值来看，原本相邻数字的差距为1，现在是0.5，最后一个维度更加“拥挤”；
3. 做了内插修改后，通常都需要微调训练，以便模型重新适应拥挤的映射关系。

#### **进制转换**

- 转到16进制，如1749变为[6, 13, 5]，那么三维向量就可以覆盖目标范围，最大可以表示163−1=4095>1999，代价是每个维度的数字从0～9变为0～15

![](/assets/nlp/Attention/Positional Encoding/11.png)

1. 原来训练好的模型已经学会了 875>874，而在16进制下同样有875>874，比较规则是一样。
2. 每个维度超过9之后(10～15)模型还能不能正常比较，但事实上一般模型也有一定的泛化能力，所以每个维度稍微往外推一些是没问题的。所以，这个转换进制的思路，甚至**可能不微调原来模型也有效。**

另外，为了进一步**缩窄外推范围**，还可以换用更小的⌈20003⌉=13，即13进制而不是16进制。

### 位置线性内插（Position Interpolation，PI）

虽然RoPE理论上可以编码任意长度的绝对位置信息，并且sin/cos计算就能将任意长度的相对位置信息表达出来，但是实验发现RoPE仍然存在外推问题，即测试长度超过训练长度之后，模型的效果会有显著的崩坏，具体表现为困惑度（Perplexity，PPL）等指标显著上升。

![](/assets/nlp/Attention/Positional Encoding/12.png)

对于预训练2048长度，外推4096长度：

- **左上角图示**：

这部分是LLM预训练的长度。蓝色点代表输入的位置索引，它们都在0到2048的范围内，即预训练范围内。此时给模型提供的输入序列长度没有超过它预训练时的最大长度。

- **右上角图示：**

这部分展示了所谓的“长度外推”（Extrapolation）情况。在这种情况下，模型被要求处理位置索引超出2048的情况，直到4096（由红色点表示）。这些位置对于模型来说是“未见过的”，因为在预训练时它们并没有涉及。当模型遇到这种更长的输入序列时，其性能可能会受到影响，因为它没有被优化来处理这种情况。

- **左下角图示：**

这部分展示了“位置线性内插”方法的应用。为了解决模型处理更长序列时的问题，研究者们提出了一个策略：将位置索引本身进行下采样或缩放。具体来说，<strong>将原本在[0, 4096]范围内索引（由蓝色和绿色点表示）缩放到[0, 2048]的范围内。</strong>通过这种方式，所有的位置索引都被映射回了模型预训练时的范围内，从而帮助模型更好地处理这些原本超出其处理能力的输入序列。

PI尝试通过重新定义 $g(m)$ 将位置索引拉伸到预训练窗口内：

- $g(m) = m / s$，其中 $s = L' / L$ 是上下文扩展比例。
- $h(\theta_d) = \theta_d$，保持频率参数不变。

这使得每个位置索引被均匀拉伸到预训练窗口内，公式变为：


$$f_W'(x_m, m, \theta_d) = f_W(x_m, \frac{m}{s}, \theta_d)$$


对于一个超过之前最大长度$L$的样本 (长度为$L'$)，通过缩放将所有位置映射回$L$区间，每个位置都不再是整数。

优点：简单有效，训练开销小。

缺点：对所有维度频率统一缩放，导致高频信息丢失，影响局部关系建模。

- **尽管PI在所有RoPE维度上实现了均等的拉伸，但我们发现PI所描述的理论插值界限在预测RoPE与LLM内部嵌入之间的复杂动态时不足够准确。**

### NTK-Aware Interpolation

token的位置信息是一维的，而 RoPE 将其扩展为$n$维复向量嵌入。 RoPE 在许多方面与傅里叶特征非常相似，因此可以将RoPE 定义为傅里叶特征的特殊一维情况。**不加区别地拉伸RoPE嵌入会导致丢失重要的高频细节(放缩**$m$<strong>时，</strong>$i$**对于的特征维度频率也变换，这可能导致特征维度对应高频信息)**，而网络需要这些高频细节来解析非常相似且非常接近的标记（描述最小距离的旋转不需要太小，以使网络能够能够检测到）。 

假设，在对PI中看到的较大上下文大小进行微调后，较短上下文大小的困惑度略有增加可能与此问题有关。 在理想情况下，对较大上下文大小的微调不会降低较小上下文大小的性能。 为了解决 RoPE 嵌入插值时丢失高频信息的问题，“NTK-aware”插值不是将 RoPE 的每个维度均等地缩放 s 倍，而是**通过减少高频和增加低频来将插值压力分散到多个维度。** 可以通过多种方式获得这样的变换，但最简单的是对$\theta$的值进行基础更改。

插值方法是线性的，这种方法在处理相近的token时可能无法准确区分它们的顺序和位置。因此，研究者提出了一种非线性的插值方案，它改变RoPE的base而不是比例，从而改变每个RoPE维度向量与下一个向量的“旋转”速度。


$$\mathbf{A}_{t,s}=\mathrm{Re}\left[\sum_{i=0}^{d/2-1}\tilde{q}_t^{(i)}\tilde{k}_s^{(i)*}e^{\mathrm{i}(t-s)\theta_d}\right]\quad\theta_d=\left(10000\cdot\alpha\right)^{-2d/D}$$


此处只是对base进行了放大，$\alpha$为放缩倍数。

NTK-Aware方法对$h(\theta_d)$引入动态调整，$g(m)$保持不变：

- $g(m) = m$
- $h(\theta_d) = b^{-2d/|D|} \cdot s^{-2d/|D|}$
- $d = 0$ 时，$h(\theta_d) = 1$，有没有$s$都不影响，因此也叫直接外推。
- $d = |D| / 2$时，$h(\theta_d) = b^{-1} \cdot s^{-1}$，变成了线性内插。

该方法可以理解为非均匀的频率缩放，介于直接外推和线性内插之间的平滑方法。 **当$d$越大，$m$除以一个越大的数，频率变低，高纬插值幅度小。 当$d$越小，$m$除以一个越小的数，频率变高，低维插值幅度大。**它主要通过对低频维度更大幅度地插值，高频维度保持不变，保留了更多高频细节。

优点：在未微调模型中显著提升长文本建模能力。

缺点：部分频率超出预训练范围，可能引发性能不稳定。

### Dynamic Scaling：动态适配插值比例， NTK-Aware Interpolation升级版

Dynamic Scaling进一步动态调整 \$$s$\$ 以适配不同上下文长度：  
$g(m) = m$

$h(\theta_d) = b^{-2d/|D|} \cdot (as - a + 1)^{-2d/|D|}$  
或者采用指数形式调整：  
$h(\theta_d) = b^{-2i/d} \cdot \exp(-a \cdot (2i + 1)^b)$  
其中，参数$a$和$b$的取值决定了缩放函数的动态灵活性。且 $a, b$需要满足$a(d/2)^b = \log k$，且 $b$的推荐范围为$[0.625, 0.75]$，指数形式公式可有效提升上下文适配能力。

### NTK-by-parts Interpolation：基于波长局部分段插值

- **基于波长的维度分类**“NTK-by-parts” 方法着重考虑RoPE公式中定义的波长$\lambda_d$。对于每个隐藏维度$d$，计算其波长 $\lambda_d = \frac{2\pi}{\theta_d} = 2\pi b^{\frac{2d}{|D|}}$ （其中$\theta_d = b^{-2d/|D|}$，$b = 10000$）。根据波长与原始上下文大小 $L$ 的比值$r(d) = \frac{L}{\lambda_d}$，将隐藏维度分为不同类别。
- **不同类别维度的插值策略**

  - **高频维度**$r(d) < \alpha$：对于波长明显小于上下文大小的维度（即$r(d) < \alpha$，实验发现对于Llama模型，$\alpha = 1$效果较好，同样也是Deepseek V3的setting），这些维度被认为包含较多高频信息，采用**线性插值**，**且插值比例为尺度因子**$s$。这种方式类似于PI方法，但避免了对高频信息的过度拉伸，从而减少高频细节的丢失。
  - **低频维度**$r(d) > \beta$：当波长大于等于上下文大小 ($r(d) > \beta$，对于Llama模型，$\beta = 32$效果较好，这里同样也是Deepseek V3的setting）时，认为这些维度对绝对位置信息更敏感，因此**不对这些维度进行插值，以保持绝对位置信息的完整性**，避免因插值导致的位置信息混淆。
  - **中间维度**：对于介于上述两种情况之间的维度，采用一种混合策略，通过引入一个 ramp 函数 $\gamma(r)$ 来确定插值程度。具体而言，这些维度的插值是在原始频率和拉伸后的频率之间进行线性插值，插值程度由 $\gamma(r(d))$ 决定。

根据上述策略，“NTK-by-parts” 方法对RoPE的修改可以用以下公式表示：定义$g(m) = m$，保持位置索引不变，

$h(\theta_d) = (1 - \gamma(r(d))) \frac{\theta_d}{s} + \gamma(r(d)) \theta_d$，根据维度的不同类别对频率参数进行调整。


$$\gamma(r) = \begin{cases} 0, & \text{if } r &lt; \alpha \\1, & \text{if } r > \beta \\\frac{r - \alpha}{\beta - \alpha}, & \text{otherwise}\end{cases}$$


- **核心优势：** 与之前的PI和“NTK-aware”插值方法相比，“NTK-by-parts”方法在处理RoPE维度时有更强的针对性。PI方法对所有维度同等插值，容易丢失高频信息；“NTK-aware”方法虽然尝试通过改变频率缩放方式来缓解问题，但会导致某些维度的外推，产生“越界”值，影响模型性能。而“NTK-by-parts”方法通过根据波长区分维度并采用不同插值策略，能够更好地平衡高频信息保留和位置关系理解，实验中可以表现的更好。

###  Yarn (NTK-aware + NTK-by-parts + Dynamic NTK)

YaRN是基于NTK-aware方法的进一步拓展，通过结合温度缩放和NTK-by-parts插值技术，全面提升长文本外推能力。它核心解决的问题是**线性内插导致的self-attention 点积的值增大**。由于**线性内插会改变旋转向量转动的幅度，原来距离较远的q,k点积由于旋转幅度变小，他们的点积结果会增大**，进而**导致Softmax操作过于“锐化”（趋向于0，1）**，使得注意力分布集中于少数位置，削弱模型对全局上下文的关注能力。 Yarn在 NTK-by-parts 基础上，引入注意力温度因子 t 来调整注意力分布：


$$\text{softmax}\left( \frac{q_m^T k_n}{t \sqrt{|D|}} \right), \quad \sqrt{\frac{1}{t}} = 0.1 \ln(s) + 1$$


优点：

1. 超低训练成本（0.1%预训练数据）。
2. 几乎兼容目前所有主流的Transformer实现。
3. 性能优越，无论是否微调均能在128k上下文中表现出色。

### 外推——**线性偏差注意力（Attention with Linear Biases，ALiBi）**

ALiBi不像标准transformer那样，在embedding层添加位置编码，而是在$q_iK^T$结果后添加一个静态的不可学习的偏置项。


$$Softamx(q_iK^T+m[-(i-1),\ldots,-2,-1,0])$$


根据token之间的距离给attention score加上一个预设好的偏置矩阵，比如$q$和$k$相对位置差 1 就加上一个 -1 的偏置，两个token距离越远这个负数就越大，代表他们的相互贡献越低。由于注意力机制一般会有多个head，这里针对每一个head会乘上一个预设好的斜率项(Slope)。

![](/assets/nlp/Attention/Positional Encoding/13.png)

$m$的设置与attention的头数有关，是2的指数差值，对于有$n$个head的注意力，$m=2^{\frac{-8}{n}},2^{2\times \frac{-8}{n}},...,2^{n\times \frac{-8}{n}}$。

如果$m=8$，使用的斜率是几何序列：


$$\frac{1}{2^1},\frac{1}{2^2},\ldots,\frac{1}{2^8}$$


如果$m=16$，使用下列几何序列：


$$\frac1{2^{0.5}},\frac1{2^1},\ldots,\frac1{2^8}$$


ALiBi方法不需要对原始网络进行改动，允许在较短的输入序列上训练模型，同时在推理时能够有效地外推到较长的序列，从而实现了更高的效率和性能。

```Python
import math
import torch
from torch import nn

def _get_interleave(n):
    def _get_interleave_power_of_2(n):
        start = (2 ** (-2 ** -(math.log2(n) - 3)))
        ratio = start
        return [start * ratio ** i for i in range(n)]

    if math.log2(n).is_integer():
        return _get_interleave_power_of_2(n)
    else:
        closest_power_of_2 = 2 ** math.floor(math.log2(n))
        return _get_interleave_power_of_2(closest_power_of_2) + \
               _get_interleave(2 * closest_power_of_2)[0::2][:n - closest_power_of_2]

def _fill_with_neg_inf(t):
    """FP16-compatible function that fills a tensor with -inf."""
    return t.float().fill_(float("-inf")).type_as(t)

def _gen_alibi_mask(n_head, max_pos):
    """used in inference only"""
    slopes = torch.Tensor(_get_interleave(n_head))
    alibi = slopes.unsqueeze(1).unsqueeze(1) * torch.arange(max_pos).unsqueeze(0).unsqueeze(0).expand(
        n_head, -1, -1)
    alibi = alibi.view(n_head, 1, max_pos)
    alibi_mask = torch.triu(
        _fill_with_neg_inf(torch.zeros([max_pos, max_pos])), 1
    )
    alibi_mask = alibi_mask.unsqueeze(0) + alibi
    return alibi_mask

```

### T5 Relative Bias

### XPos

## LLaMA 2 Long中的位置编码
