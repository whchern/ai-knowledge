---
title: "Beam Search"
order: 0
updated: 2026-02-28
---

Check : https://www.cnblogs.com/dangui/p/14691132.html

Beam Search 对贪心搜索进行了改进，扩大了搜索空间，更容易得到全局最优解。Beam Search 包含一个参数 beam size k，表示每一时刻均保留得分最高的 k 个序列，然后下一时刻用这 k 个序列继续生成。示意图如下所示：

![](/assets/nlp/LLM/Generation/Beam Search/01.png)

在sequence models中，input text $\{x^{<1>}, \dots, x^{<T_x>}\}$ 输入Encoder，再通过Decoder，softmax层会输出词表大小 $|V|$ 个输出概率值。

Beam Search的步骤：

1. 找到第一个输出的概率值 $P(y^{<1>}|x)$，取最大的前 $B$ 个单词保存。
2. 分别计算前面 $B$ 种情况下的Decoder输出$P(y^{<2>}|x, y^{<1>})$，将会有 $B \cdot |V|$ 个结果，最大化整个句子的概率$P(y^{<1>}, y^{<2>}|x) = P(y^{<1>}|x)P(y^{<2>}|x, y^{<1>})$，即第一个、第二个词对有最大的概率，从中选择概率最高的 $B$ 个结果并保存。

  3. 每一步都有 $B$ 个网络副本，来评估下一个单词的概率。继续计算并选择，直到出现句尾符号 &lt;EOS>。

> **B的选择：**
> 
> - B越大（10\~100），考虑的情况越多，得到更好的结果，计算量越大，速度越慢。
> - B取小（1\~10），得到的结果可能不够好，计算速度快。
> - 一般选择B=10。

```Python
import numpy as np
from typing import List, Tuple, Dict
import heapq

class Hypothesis:
    """存储单个假设的信息"""
    def __init__(self, tokens: List[int], score: float = 0.0, unk_count: int = 0):
        self.tokens = tokens  # 生成的 token 序列
        self.score = score    # 累积分数（log概率）
        self.unk_count = unk_count  # UNK token 数量
    
    def __lt__(self, other):
        """用于优先队列比较"""
        return self.score > other.score  # 分数高的优先
    
    def copy(self):
        return Hypothesis(
            tokens=self.tokens.copy(),
            score=self.score,
            unk_count=self.unk_count
        )


class BeamSearch:
    def __init__(self, 
                 beam_size: int = 5,
                 max_length: int = 50,
                 max_unk_count: int = 3,
                 unk_token: int = 3,  # UNK token 的 ID
                 eos_token: int = 2,   # EOS token 的 ID
                 pad_token: int = 1,   # PAD token 的 ID
                 length_penalty: float = 0.6):
        """
        Args:
            beam_size: beam size
            max_length: 生成序列的最大长度
            max_unk_count: 允许的最大 UNK 数量
            unk_token: UNK token 的 ID
            eos_token: EOS token 的 ID
            pad_token: PAD token 的 ID
            length_penalty: 长度惩罚系数
        """
        self.beam_size = beam_size
        self.max_length = max_length
        self.max_unk_count = max_unk_count
        self.unk_token = unk_token
        self.eos_token = eos_token
        self.pad_token = pad_token
        self.length_penalty = length_penalty
    
    def filter_hypotheses(self, hypotheses: List[Hypothesis]) -> List[Hypothesis]:
        """
        过滤包含过多 UNK 的 hypotheses
        """
        filtered = []
        for hypo in hypotheses:
            if hypo.unk_count <= self.max_unk_count:
                filtered.append(hypo)
        return filtered
    
    def calculate_score(self, score: float, length: int) -> float:
        """
        应用长度惩罚的分数计算
        """
        penalty = ((5 + length) / 6) ** self.length_penalty
        return score / penalty
    
    def search(self, 
               model,
               src_input: np.ndarray,
               src_length: int) -> List[Hypothesis]:
        """
        Beam Search 主函数
        
        Args:
            model: 包含 encoder 和 decoder 的模型
            src_input: 源序列输入
            src_length: 源序列长度
        
        Returns:
            排序后的 hypotheses 列表
        """
        # 初始化
        batch_size = 1
        start_token = 0  # SOS token
        
        # 编码源序列
        encoder_output, encoder_hidden = model.encode(src_input, src_length)
        
        # 初始化 hypotheses
        hypotheses = [Hypothesis(tokens=[start_token], score=0.0, unk_count=0)]
        
        completed_hypotheses = []
        
        for step in range(self.max_length):
            # 准备当前步的输入
            current_tokens = [h.tokens[-1] for h in hypotheses]
            current_tokens = np.array(current_tokens).reshape(-1, 1)
            
            # 扩展 hypotheses
            expanded_hypotheses = []
            
            for i, hypo in enumerate(hypotheses):
                # 获取 decoder 输出（这里简化，实际需要传递正确的 hidden state）
                if step == 0:
                    decoder_hidden = encoder_hidden
                else:
                    decoder_hidden = None  # 需要从前一步传递
                
                # 获取词汇表概率分布
                # log_probs: [vocab_size]
                log_probs = model.decode_step(
                    current_tokens[i:i+1], 
                    encoder_output, 
                    decoder_hidden
                )
                log_probs = log_probs[0]  # [vocab_size]
                
                # 获取 top-k 候选
                top_k_values, top_k_indices = self.get_top_k(log_probs, k=self.beam_size * 2)
                
                # 扩展当前 hypothesis
                for k in range(len(top_k_values)):
                    new_token = top_k_indices[k]
                    new_score = hypo.score + top_k_values[k]
                    
                    # 统计 UNK 数量
                    new_unk_count = hypo.unk_count
                    if new_token == self.unk_token:
                        new_unk_count += 1
                    
                    # 创建新 hypothesis
                    new_hypo = hypo.copy()
                    new_hypo.tokens.append(new_token)
                    new_hypo.score = new_score
                    new_hypo.unk_count = new_unk_count
                    
                    expanded_hypotheses.append(new_hypo)
            
            # 应用 hypothesis filtering
            expanded_hypotheses = self.filter_hypotheses(expanded_hypotheses)
            
            # 注意：filtering 后 beam size 可能暂时降低
            
            # 按分数排序并选择 top-k
            expanded_hypotheses.sort(key=lambda x: x.score, reverse=True)
            
            # 分离已完成和未完成的 hypotheses
            new_hypotheses = []
            for hypo in expanded_hypotheses:
                if hypo.tokens[-1] == self.eos_token:
                    # 应用长度惩罚
                    final_score = self.calculate_score(hypo.score, len(hypo.tokens))
                    hypo.score = final_score
                    completed_hypotheses.append(hypo)
                else:
                    new_hypotheses.append(hypo)
                
                if len(new_hypotheses) >= self.beam_size:
                    break
            
            # 更新 hypotheses
            hypotheses = new_hypotheses[:self.beam_size]
            
            # 如果没有活跃的 hypotheses，提前结束
            if len(hypotheses) == 0:
                break
        
        # 如果还没有完成的 hypotheses，强制结束
        if len(completed_hypotheses) == 0:
            for hypo in hypotheses:
                hypo.tokens.append(self.eos_token)
                final_score = self.calculate_score(hypo.score, len(hypo.tokens))
                hypo.score = final_score
                completed_hypotheses.append(hypo)
        
        # 按最终分数排序
        completed_hypotheses.sort(key=lambda x: x.score, reverse=True)
        
        return completed_hypotheses[:self.beam_size]
    
    def get_top_k(self, log_probs: np.ndarray, k: int) -> Tuple[np.ndarray, np.ndarray]:
        """
        获取 top-k 概率和对应的 token 索引
        """
        indices = np.argsort(log_probs)[::-1][:k]
        values = log_probs[indices]
        return values, indices


# ==================== 使用示例 ====================

class DummyModel:
    """示例模型（实际使用时替换为真实模型）"""
    def __init__(self, vocab_size=10000, hidden_size=512):
        self.vocab_size = vocab_size
        self.hidden_size = hidden_size
    
    def encode(self, src_input, src_length):
        """编码源序列"""
        # 这里返回随机值，实际应该用真实的 encoder
        batch_size = src_input.shape[0]
        encoder_output = np.random.randn(batch_size, src_length, self.hidden_size)
        encoder_hidden = np.random.randn(batch_size, self.hidden_size)
        return encoder_output, encoder_hidden
    
    def decode_step(self, token, encoder_output, decoder_hidden):
        """
        decoder 单步推理
        返回: log_probs [batch_size, vocab_size]
        """
        batch_size = token.shape[0]
        # 这里返回随机概率，实际应该用真实的 decoder
        log_probs = np.random.randn(batch_size, self.vocab_size)
        log_probs = log_probs - np.max(log_probs, axis=1, keepdims=True)  # 数值稳定
        log_probs = log_probs - np.log(np.sum(np.exp(log_probs), axis=1, keepdims=True))
        return log_probs


# 测试代码
if __name__ == "__main__":
    # 创建模型
    model = DummyModel(vocab_size=1000)
    
    # 创建 beam search
    beam_search = BeamSearch(
        beam_size=5,
        max_length=20,
        max_unk_count=2,
        unk_token=3,
        eos_token=2,
        length_penalty=0.6
    )
    
    # 准备输入
    src_input = np.array([[1, 4, 5, 6, 2]])  # [batch_size, seq_length]
    src_length = 5
    
    # 运行 beam search
    results = beam_search.search(model, src_input, src_length)
    
    # 输出结果
    print(f"生成了 {len(results)} 个 hypotheses:")
    for i, hypo in enumerate(results):
        print(f"\nHypothesis {i+1}:")
        print(f"  Tokens: {hypo.tokens}")
        print(f"  Score: {hypo.score:.4f}")
        print(f"  UNK count: {hypo.unk_count}")
```

## Beam Search的优化

### Hypothesis filtering：候选过滤

通过控制 unknown words (UNK) 的数量来过滤 beam search 生成的 hypotheses 。当一个 hypothesis 包含太多 UNK token 时，将其丢弃。

```Python
max_num_unks = 3  # 允许的最大 UNK 数量
pre_filter_factor = 1.5  # 预过滤因子（可选）
beam_size = 5  # 原始 beam size

def filter_hypotheses(hypotheses, max_num_unks):
    """
    过滤包含过多 UNK 的 hypotheses
    
    Args:
        hypotheses: 当前的 hypothesis 列表
        max_num_unks: 允许的最大 UNK 数量
    
    Returns:
        filtered_hypotheses: 过滤后的 hypotheses
    """
    filtered_hypotheses = []
    
    for hypo in hypotheses:
        # 统计 hypothesis 中 UNK 的数量
        unk_count = count_unk_tokens(hypo)
        # 如果 UNK 数量不超过阈值，保留该 hypothesis
        if unk_count <= max_num_unks:
            filtered_hypotheses.append(hypo)
        # 否则丢弃（drop）
    return filtered_hypotheses

def count_unk_tokens(hypothesis):
    """统计 hypothesis 中 UNK token 的数量"""
    unk_token = "<UNK>"  # 或具体的 UNK token
    return hypothesis.tokens.count(unk_token)
```

### Length normalization：惩罚短句

如果一个句子很长，那么这个句子的概率会很低，因为多个小于1的数字相乘得到一个更小的概率值。这个目标函数会倾向于短的输出，因为短句子的概率由更少数的小于1的数字乘积得到。


$$\arg \max_{y} \prod_{t=1}^{T_y} P(y^{&lt;t>} | x, y^{&lt;1>}, \dots, y^{&lt;t-1>})$$


$$\arg \max_{y} \sum_{t=1}^{T_y} \log P(y^{&lt;t>} | x, y^{&lt;1>}, \dots, y^{&lt;t-1>})$$


$$\frac{1}{T_y^{\alpha}} \sum_{t=1}^{T_y} \log P(y^{&lt;t>} | x, y^{&lt;1>}, \dots, y^{&lt;t-1>})$$


引入归一化，降低输出长句子的惩罚，一般$α=0.7$

- $α=0$，不归一化。
- $α=1$，标准的长度归一化。

### **Coverage Normalization**

Coverage Normalization 是 length normalization 和 coverage penalty 的结合。其中$X$是source，$Y$是当前target， $lp$是 length normalization，$cp$是 coverage penalty。$p_{i,j}$是第$j$个target对应第$i$个输入的Attention值。超参数$α$和$β$分别控制length normalization 和 coverage penalty。如果$α=0$&$β=0$，Decoder就退回普通的Beam Search。


$$\begin{equation}s(Y, X) = \log \left( \frac{P(Y|X)}{lp(Y)} \right) + cp(X; Y)\end{equation}$$


$$\begin{equation}lp(Y) = \frac{(5 + |Y|)^{\alpha}}{(5 + 1)^{\alpha}}\end{equation}$$


$$\begin{equation}cp(X; Y) = \beta \sum_{i=1}^{|X|} \log \left( \min \left( \sum_{j=1}^{|Y|} p_{i,j}, 1.0 \right) \right),\end{equation}$$


### **Search algorithms：Best-First Beam Search**

Best-First Beam Search 可以在更短时间内得到和 标准Beam Search 相同的搜索结果。

- 使用优先队列，按分数排序而非时间步
- 优先扩展分数最高的假设
- 利用评分函数的单调性（monotonicity）保证最优性

https://blog.csdn.net/c9Yv2cf9I06K2A9E/article/details/108211475
