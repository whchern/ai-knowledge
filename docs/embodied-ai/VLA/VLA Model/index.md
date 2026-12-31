---
title: "VLA Model"
order: 2
updated: 2026-09-12
---

## OpenVLA

### 模型结构

![](/assets/embodied-ai/VLA/VLA Model/_index/01.png)

- Prismatic-7B VLM 架构：
- Prismatic VLM 是在上述组件的基础上进行微调的，使用的是 LLaVA 1.5 混合数据集。这个数据集总共约包含 100 万个来自开源数据集的图像 - 文本和纯文本数据样本 

  - **visual encoder 600M**： DinoV2+SigLIP
  
    - DinoV2：
    
      - 自监督学习，self-Distillation
      - 从大量的未标注的图像中学习丰富的视觉特征
      - 采用student-teacher网络
      - 关注图像的局部细节和空间信息
    - SigLIP（Sigmoid Loss for Language-Image Pre-Training）
    
      - 通过引入Sigmoid损失函数，提高图像-文本对齐的效率和效果，仅作用于图像-文本对，不需要计算全局的相似度归一化
      - 提取图像的全局语义特征
  - **LLM：Llma2 7B**
  - **MLP projector：2 layers** 

### 参考

[使用LIBERO轨迹微调OpenVLA的数据准备](https://zhuanlan.zhihu.com/p/1929949941314351788)

[记录openVLA的LIBERO评估复现过程](https://juejin.cn/post/7482949461565538315)
