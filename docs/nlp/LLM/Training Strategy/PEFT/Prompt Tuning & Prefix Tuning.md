---
title: "Prompt Tuning & Prefix Tuning"
order: 1
updated: 2026-03-01
---

这两种方法都属于 PEFT 中的“增加式”（Additive）微调。它们的共同点是：**冻结原始参），只在输入端或内部层增加输入前缀。**

### Prompt Tuning (提示微调)

#### 具体做法：

1. **添加虚拟Token：** 在输入文本（Hard Prompt）前面拼接一段软提示（Soft Prompt）。这通常是一串随机初始化的可训练向量。
2. **冻结模型：** 在训练过程中，冻结整个模型的参数，只有soft prompt向量会被更新。
3. <strong>数学表达：</strong>假设原始输入向量为 $X$，加入 $k$ 个可学习的向量 $P$，则模型的输入变为：$X' = [P; X]$模型在计算时会把 $P$ 当作上下文的一部分。

### Prefix Tuning (前缀微调)

#### 具体做法：

1. **全层渗透：** Prompt Tuning 只改了最开始的输入层，而 Prefix Tuning 会在 **Transformer 的每一层** 都加上一串可学习的向量（Prefix）。
2. **修改 Attention：** 在计算自注意力（Self-Attention）时，模型不仅看原始的 Key 和 Value，还会看到额外加进去的那几组 Prefix_K 和 Prefix_V。
3. <strong>结构：</strong>对于每一层，计算变为：$Attention(Q, [P_k; K], [P_v; V])$其中 $P_k$ 和 $P_v$ 就是训练出来的“前缀”。

> 相比Lora，增加前缀的方式会**占用上下文窗口**
