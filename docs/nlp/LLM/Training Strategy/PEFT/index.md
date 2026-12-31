---
title: "PEFT"
order: 2
updated: 2026-03-01
---

**PEFT** 是 **Parameter-Efficient Fine-Tuning** 的缩写，即**参数高效微调**。

- **常见的PEFT方法**

  1. [LoRA](/nlp/LLM/Training Strategy/PEFT/LoRA) (Low-Rank Adaptation, 低秩自适应) 

  - **做法：** 冻结原始模型权重，在旁边外挂两个非常“窄”的矩阵（低秩矩阵）。

  1. [Prompt Tuning / Prefix Tuning](/nlp/LLM/Training Strategy/PEFT/Prompt Tuning & Prefix Tuning) (提示微调)

  - **做法：** 在输入的文本前面，加入一串可以被训练的“虚拟 Token”。 这就像是给模型输入一段只有它自己能听懂的“咒语”，通过改变咒语来引导模型输出你想要的结果。

  1. Adapters (适配器微调)

  - **做法：** 在模型的每一层神经网络中间，强行插入一两个小型的新层（Adapter 层）。
