---
title: "Evaluation"
order: 3
updated: 2026-02-26
---

## generation

1. **Temperature 取值范围**:`(0，+∞)`，温度越高越活跃，结果越富有变化；温度越低越稳定，结果越固定。

   1. temperature设的很大（大于1，高温），则除后logits的值就都非常小，在求softmax的时候各个位置的概率就会很均匀，在后续利用top_k和top_p进行采样时就会让采样具有多样性，结果也会更富有变化；
   2. temperature设的很小（趋近0，低温），则会导致logits更容易出现一个很大的值，在求softmax的时候就会导致某个token的概率很大，进而就会导致后续的采样结果更确定；
   3. temperature=1（中温）时候根据概率标记，偏见较少。

   > 另外标准
   > 
   > - 低温度（0 ⩽⩽ Temperature &lt;&lt; 0.3）时输出更 “精准、确定”。适用场景： 事实性任务：如问答、数据计算、代码生成； 严谨性场景：法律条文解读、技术文档撰写、学术概念解释等场景。
   > - 中温度（0.3 ⩽⩽ Temperature &lt;&lt; 0.7）：输出 “平衡、自然”。适用场景： 日常对话：如客服交互、聊天机器人； 常规创作：如邮件撰写、产品文案、简单故事创作。
   > - 高温度（0.7 ⩽⩽ Temperature &lt;&lt; 2）：输出 “创新、发散”。适用场景： 创意性任务：如诗歌创作、科幻故事构思、广告 slogan brainstorm、艺术灵感启发； 发散性思考。
2. **Top_k**取值单位：`[1, vocab_size]`

   - 从softmax的输出中选择前k大值，如果top_k等于0相当于softmax的所有输出均参与后面的采样。由于softmax的输出分布极为不均匀，往往只有一个或者几个较大的值，其他的值都接近于0。如果不设置top_k，一些概率很小的token也会参与采样，可能会导致结果过于发散(当然这种情况的概率也很低)，所以一般都会设置top_k；
   - 代码在求得top_k的概率和位置之后，将这k个值散布到和原始probs相同大小的零tensor中再归一化，这相当于把top_k之外的所有位置都置零。概率为0的位置在后续采样的时候就不会被选中。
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
