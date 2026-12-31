---
title: "RynnBrain"
order: 0
updated: 2026-03-18
---

[RynnBrain: Open Embodied Foundation Models](https://www.alphaxiv.org/abs/2602.14979?chatId=019cffc7-8d95-705e-a12d-f3d1c4cd638c)

![](/assets/embodied-ai/VLA/Embodied VLM/RynnBrain/01.png)

## Physics-Aware Spatio-temporal Pretraining

1. Unified Spatio-temporal Representation

   - 将图像与视频当作统一视觉模态视觉输入$V$会被表示为frames sequence $\{I_t\}^T_{t=1}$，对于视频，frames会被均匀采样，并通过时间位置嵌入进行增强，以编码帧序信息。
2. Physically Grouded Output Space

   - 所有空间entites（bouding box，point，trajectory waypoints）都会被归一化到[0,1000]和编码为整数token
   - 输入格式$(V, Q, entites, (t))$

## Chain-of-Point (CoP) 训练

该模块通过“冷启动 SFT”和“强化学习”两步走，解决具身智能中的幻觉问题，实现文本推理与空间定位的交替。

### 冷启动有监督微调 (Cold-Start SFT)

- **策略：** 全参数微调，使用 AdamW 优化器和余弦学习率调度。
- **数据构造：**

  - 使用 Qwen3-VL-235B 预生成步骤化的文本推理链。
  - 通过内部模型识别实体，并由人工在视频中选择最清晰的帧进行标注（Area 标点，Object 标框）。
  - 将标注结果以 `&lt;object/area> &lt;frame n>: (coords) &lt;/object/area>` 的格式嵌入推理文本中。
- **关键参数：**

  - 学习率：LM/Projector 为 $1\times 10^{-5}$，Vision Encoder 为 $2\times 10^{-6}$。
  - 视频采样：2 FPS，最高支持 2048 帧。
  - 上下文长度：16,384 Tokens。

### 强化学习 (Reinforcement Learning - GRPO)

- **算法：** 采用 **GRPO (Group Relative Policy Optimization)**。该算法通过组内得分估计基准，无需单独的 Critic 网络，显著节省显存。
- **奖励设计 (Reward Design)：**

  - **轨迹奖励：** 使用离散 Fréchet 距离（DFD）评估预测路径与真实路径的形状一致性。
  - **交互奖励：** 使用双向平均欧几里得距离（Chamfer 距离变体）评估交互点精度。
- **配置：** 组大小 $G=5$，训练 10 Epochs，KL 系数 $\beta=0.02$。
