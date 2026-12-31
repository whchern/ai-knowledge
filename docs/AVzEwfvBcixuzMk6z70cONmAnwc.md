---
title: "模型参数"
lastUpdated: "2026-02-26"
---

## 采样参数

1. **Temperature** $p_i^{(T)} = \frac{e^{z_i/T}}{\sum_{j=1}^{k} e^{z_j/T}}$**取值范围**:`(0，+∞)`，温度越高越活跃，结果越富有变化；温度越低越稳定，结果越固定。

   1. temperature设的很大（大于1，高温），则除后logits的值就都非常小，在求softmax的时候各个位置的概率就会很均匀，在后续利用top_k和top_p进行采样时就会让采样具有多样性，结果也会更富有变化；
   2. temperature设的很小（趋近0，低温），则会导致logits更容易出现一个很大的值，在求softmax的时候就会导致某个token的概率很大，进而就会导致后续的采样结果更确定；
   3. temperature=1（中温）时候根据概率标记，偏见较少。
2. **Top_k**取值单位：`[1, vocab_size]`

   - <strong>从softmax的输出中选择前k大值，如果top_k等于0相当于softmax的所有输出均参与后面的采样。</strong>由于softmax的输出分布极为不均匀，往往只有一个或者几个较大的值，其他的值都接近于0。如果不设置top_k，一些概率很小的token也会参与采样，可能会导致结果过于发散(当然这种情况的概率也很低)，所以一般都会设置top_k；
   - 代码在求得top_k的概率和位置之后，**将这k个值散布到和原始probs相同大小的零tensor中再归一化**，这相当于把top_k之外的所有位置都置零。概率为0的位置在后续采样的时候就不会被选中。
3. **Top_p** 取值范围：`(0，1)`

   - 从累积概率的角度对softmax或者top_k之后的token位置进行进一步的筛选。代码首先会对probs进行降序排序，然后计算累积概率，找到累积概率首次超过top_p的位置，截断此后的所有概率；
   - top_p能在保持多样性的同时，避免极端小概率事件的影响，使结果更可控。通过合理设置top_k和top_p，能在精确性和多样性间找到平衡；
   - 例如，当top_p设为0.9时，意味着只保留累积概率达到90%的前几个token，其余的则被舍弃。这样既保证了采样结果的丰富性，又避免了低概率token的干扰，使得生成文本在可控范围内更具质量和连贯性。

```Python
def do_sampling(logits: torch.Tensor, temperature=1.0, top_k=20, top_p=0.8):
    if temperature != 1.0:
        logits = logits / temperature
    probs = F.softmax(logits, dim=-1)
    
    if top_k != 0:
        top_k_probs, top_k_indices = torch.topk(probs, top_k)
        probs = torch.zeros_like(probs).scatter_(0, top_k_indices, top_k_probs)
        probs = probs / probs.sum()
    
    if top_p > 0.0:
        sorted_probs, sorted_indices = torch.sort(probs, descending=True)
        cumulative_probs = torch.cumsum(sorted_probs, dim=-1)
        sorted_indices_to_remove = cumulative_probs > top_p #前0后1的数组
        sorted_indices_to_remove[0] = 0 #确保要保留一个
        
        indices_to_remove = sorted_indices[sorted_indices_to_remove]
        probs[indices_to_remove] = 0
        probs = probs / probs.sum()
    
    token_index = torch.multinomial(probs, 1)
    # token_index = torch.argmax(probs) # 确定选择概率最大的，贪婪采样
    return token_index
```

## 模型设置

1. **Max Length**：通过调整 `max length` 来控制大模型生成的 token 数。指定 Max Length 有助于防止大模型生成冗长或不相关的响应并控制成本。

   - **截断逻辑**：如果模型达到了 Max Length 但输出尚未结束（即没有生成 Stop Token），系统前端需要处理“断头句”。通常的做法是在 UI 上提示“输出已达到上限”，或提供“继续生成”的按钮。
2. **Stop Sequences**：`stop sequence` 是一个字符串，可以阻止模型生成 token，指定 `stop sequences` 是控制大模型响应长度和结构的另一种方法。例如，通过添加 “11” 作为 `stop sequence` 来告诉模型生成不超过 10 个项的列表。
3. **Frequency Penalty**：`frequency penalty` 是对下一个生成的 token 进行惩罚，这个惩罚和 token 在响应和提示中已出现的次数成比例， `frequency penalty` 越高，某个词再次出现的可能性就越小，这个设置通过给重复数量多的 Token 设置更高的惩罚来**减少响应中单词的重复**。
4. **Presence Penalty**：`presence penalty` 也是对重复的 token 施加惩罚，但与 `frequency penalty` 不同的是，惩罚对于所有重复 token 都是相同的。出现两次的 token 和出现 10 次的 token 会受到相同的惩罚。 此设置**可防止模型在响应中过于频繁地生成重复的词（更有创造性）**。 如果希望模型生成多样化或创造性的文本，可以设置更高的 `presence penalty`，如果希望模型生成更专注的内容，您可以设置更低的 `presence penalty`。

```Python
def generate(prompt, max_length, stop_sequences):
    tokens = tokenize(prompt)
    for _ in range(max_length):
        # 1. 预测下一个 Token 的概率分布
        logits = model.predict(tokens)
        
        # 2. 采样选择最优 Token
        next_token = sample(logits)
        
        # 3. 检查是否命中 Stop Sequence
        current_text = decode(tokens + [next_token])
        if any(stop_seq in current_text for stop_seq in stop_sequences):
            break
            
        tokens.append(next_token)
    return decode(tokens)
    
    
import numpy as np

def apply_penalties(logits, token_counts, alpha_f, alpha_p):
    """
    logits: 模型输出的原始分数向量
    token_counts: 一个字典，记录每个 token 出现的次数
    alpha_f: Frequency Penalty 系数
    alpha_p: Presence Penalty 系数
    """
    for token_id, logit in enumerate(logits):
        count = token_counts.get(token_id, 0)
        has_appeared = 1 if count > 0 else 0
        
        # 应用惩罚：分数越低，稍后被选中的概率越小
        logits[token_id] -= (count * alpha_f + has_appeared * alpha_p)
        
    return logits
```
