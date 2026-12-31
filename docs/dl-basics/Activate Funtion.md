---
title: "Activate Funtion"
order: 1
updated: 2026-05-21
---

## 非线性激活函数

- 激活函数为神经网络引入非线性特性

1. 恒等函数：


$$f(x) = x,\,f'(x) = 1$$


值域：$(-\infty,+\infty)$

1. Sigmoid：


$$f(x) = \frac{1}{1+e^{-x}} ,\,f'(x) = f(x)(1-f(x))$$


值域：$(0,1)$


![](/assets/dl-basics/Activate Funtion/01.png)


![](/assets/dl-basics/Activate Funtion/02.png)


1. 双曲正切函数 Tanh：


$$f(x) = \frac{e^x-e^{-x}}{e^x+e^{-x}},\,f'(x) = 1-f(x)^2$$


值域：$(-1,1)$


![](/assets/dl-basics/Activate Funtion/03.png)


![](/assets/dl-basics/Activate Funtion/04.png)


1. Softplus：


$$f(x) = \ln(1+e^{x}),\,f'(x) = \frac{1}{1+e^{-x}}$$


值域：$(0,+\infty)$


![](/assets/dl-basics/Activate Funtion/05.png)


![](/assets/dl-basics/Activate Funtion/06.png)


1. Mish：


$$\begin{aligned}f(x) &= x\tanh(\text{softplus}(x))=x\tanh(\ln(1+e^{x})),\,f'(x) = \frac{e^x\omega}{\delta ^2}\\\omega &= 4(x+1)+4e^{2x}+e^{3x}+e^x(4x+6),\,\delta = 2e^x+e^{2x}+2\end{aligned}$$


值域：$(0,+\infty)$


![](/assets/dl-basics/Activate Funtion/07.png)


![](/assets/dl-basics/Activate Funtion/08.png)


1. ReLU（修正线性单元）：


$$f(x) = \max(x,0),\,f'(x) = \begin{cases} 1, &x\geq 0\\ 0, &x&lt;0\\ \end{cases}$$


值域：$[0,+\infty)$


![](/assets/dl-basics/Activate Funtion/09.png)


![](/assets/dl-basics/Activate Funtion/10.png)


1. ReLU6：


$$f(x) = \min(6,\max(x,0)),\,f'(x) = \begin{cases} 1, &0\leq x\leq 6\\ 0, &\text{其他}\\ \end{cases}$$


值域：$[0,6]$


![](/assets/dl-basics/Activate Funtion/11.png)


![](/assets/dl-basics/Activate Funtion/12.png)


1. Leaky ReLU/PReLU：


$$f(x) = \begin{cases} x, &x\geq 0\\ \alpha x, &x&lt;0\\ \end{cases} ,\,f'(x) = \begin{cases} 1, &x\geq 0\\ \alpha , &x&lt;0\\ \end{cases}$$


其中 $\alpha=0.01$，当 $\alpha$ 为可学习参数时，该激活函数称为 PReLU。

值域：$(-\infty ,+\infty)$


![](/assets/dl-basics/Activate Funtion/13.png)


![](/assets/dl-basics/Activate Funtion/14.png)


1. ELU（指数线性单元）：


$$f(x) = \begin{cases} x, &x\geq 0\\ \alpha(e^x-1), &x&lt;0\\ \end{cases} ,\,f'(x) = \begin{cases} 1, &x\geq 0\\ \alpha e^x , &x&lt;0\\ \end{cases}$$


值域：$(-\alpha ,+\infty )$


![](/assets/dl-basics/Activate Funtion/15.png)


![](/assets/dl-basics/Activate Funtion/16.png)


1. SELU（缩放指数线性单元）：


$$f(x) = \begin{cases} x, &x\geq 0\\ \lambda \alpha(e^x-1), &x&lt;0\\ \end{cases} ,\,f'(x) = \begin{cases} 1, &x\geq 0\\ \lambda \alpha e^x , &x&lt;0\\ \end{cases}$$


      其中 $\lambda = 1.0507$ 且 $\alpha = 1.67326$。

值域：$(-\lambda \alpha ,+\infty )$


![](/assets/dl-basics/Activate Funtion/17.png)


![](/assets/dl-basics/Activate Funtion/18.png)


1. GELU（高斯误差线性单元）：


$$\begin{aligned}f(x) &= 0.5x\left(1+\tanh\left(\sqrt{2/\pi}(x+0.044715x^3)\right)\right)\\f'(x) &= 0.5\tanh(0.0356774x^3+0.797885x)\\&+(0.0535161x^3+0.398942x)\text{sech}^2(0.0356774x^3+0.797885x) + 0.5\end{aligned}$$


值域：$(-0.17\ldots,+\infty )$


![](/assets/dl-basics/Activate Funtion/19.png)


![](/assets/dl-basics/Activate Funtion/20.png)


1. SiLU（Sigmoid 线性单元）：


$$\begin{aligned}f(x) &= x\sigma (x)= \frac{x}{1+e^{-x}} \\f'(x) &= \sigma (x)+ x\sigma (x)(1-\sigma (x))\end{aligned}$$


![](/assets/dl-basics/Activate Funtion/21.png)


![](/assets/dl-basics/Activate Funtion/22.png)


1. Swish：


$$\begin{aligned}f(x) &= x\sigma (\beta x)= \frac{x}{1+e^{-\beta x}} \\f'(x) &= \sigma (\beta x)+\beta x\sigma (\beta x)(1-\sigma (\beta x))\end{aligned}$$


![](/assets/dl-basics/Activate Funtion/23.png)


![](/assets/dl-basics/Activate Funtion/24.png)


1.  GLU（门控线性单元）：


$$GLU(X,W,V,b,c)=\sigma(XW+b)\otimes (XV+c)$$


            其中 $\sigma$ 表示 Sigmoid 函数，$\otimes$ 表示逐元素乘法。


![](/assets/dl-basics/Activate Funtion/25.png)


![](/assets/dl-basics/Activate Funtion/26.png)


1.  SwiGLU：


$$SwiGLU(X,W,V,b,c)=\text{Swish}(XW+b)\otimes (XV+c)$$


1. Softmax：


$$f(x_i) = \frac{e^{x_i}}{\sum^{n}_{j=1}e^{x_j}}$$


值域：$(0,1)$

1. Spatial Softmax:若输入的所有特征（logit)一致，softmax后会变成等概率，最终会把坐标拉向patch几何中点相比平均池化，spatial softmax能保留空间信息，但存在丢失全局强度和多目标信息的问题，因此在 Spatial Softmax 提取出 $(x, y)$ 坐标后，通常会**把原本二维特征图的最大值（Max）或平均值（Mean）作为一个额外的标量，拼接（Concat）到坐标向量后面**。这样，既保留了空间坐标，又把“特征有多强/是否存在”的全局信息给补了回来。

   ```Python
   import torch
   
   # 初始热力图        
   heatmap = torch.randn(32, 30, 16, 16)  # [batch, n_kp, height, width]
   
   print(f"原始形状: {heatmap.shape}")
   # 输出: 原始形状: torch.Size([32, 30, 16, 16])
   
   # ============ 第一步：沿宽度维度边际化 ============
   s_h = torch.mean(heatmap, dim=3)  # 对第3维(width)取平均
   print(f"s_h (沿宽度边际化): {s_h.shape}")
   # 输出: s_h (沿宽度边际化): torch.Size([32, 30, 16])
   # 每个[batch, n_kp]位置现在有16个值，代表16行的边际分布
   
   sm_h = torch.softmax(s_h, dim=-1)  # 最后一维应用softmax
   print(f"sm_h (softmax后): {sm_h.shape}")
   # 输出: sm_h (softmax后): torch.Size([32, 30, 16])
   
   # 计算y坐标（height方向）
   y_axis = torch.linspace(0, 1, 16)  # [16]
   kp_h = torch.sum(sm_h * y_axis, dim=-1, keepdim=True)  # [32, 30, 1]
   kp_h = kp_h.squeeze(-1)  # [32, 30]
   print(f"kp_h (y坐标): {kp_h.shape}")
   # 输出: kp_h (y坐标): torch.Size([32, 30])
   
   # ============ 第二步：沿高度维度边际化 ============
   s_w = torch.mean(heatmap, dim=2)  # 对第2维(height)取平均
   print(f"s_w (沿高度边际化): {s_w.shape}")
   # 输出: s_w (沿高度边际化): torch.Size([32, 30, 16])
   # 每个[batch, n_kp]位置现在有16个值，代表16列的边际分布
   
   sm_w = torch.softmax(s_w, dim=-1)  # 最后一维应用softmax
   print(f"sm_w (softmax后): {sm_w.shape}")
   # 输出: sm_w (softmax后): torch.Size([32, 30, 16])
   
   # 计算x坐标（width方向）
   x_axis = torch.linspace(0, 1, 16)  # [16]
   kp_w = torch.sum(sm_w * x_axis, dim=-1, keepdim=True).squeeze(-1)  # [32, 30]
   print(f"kp_w (x坐标): {kp_w.shape}")
   # 输出: kp_w (x坐标): torch.Size([32, 30])
   
   # ============ 最后：堆叠坐标 ============
   kp = torch.stack([kp_h, kp_w], dim=-1)  # [32, 30, 2]
   print(f"最终KP形状: {kp.shape}")
   # 输出: 最终KP形状: torch.Size([32, 30, 2])
   
   # 更加标准spatial softmax
   import torch
   import torch.nn.functional as F
   
   # 初始热力图 [B, C, H, W]
   heatmap = torch.randn(32, 30, 16, 16)  
   B, C, H, W = heatmap.shape
   
   # ============ 第一步：全局 2D Softmax ============
   # 将展平空间维度 [B, C, H*W]，在整个层面上做 Softmax
   heatmap_flat = heatmap.view(B, C, H * W)
   probs = F.softmax(heatmap_flat, dim=-1) 
   probs = probs.view(B, C, H, W)  # 恢复形状 [32, 30, 16, 16]
   
   # ============ 第二步：创建 2D 坐标网格 ============
   # 预先生成 X 和 Y 方向的归一化坐标（0 到 1 之间）
   # indexing='ij' 确保 y 对应行(H)，x 对应列(W)
   y_coords, x_coords = torch.meshgrid(
       torch.linspace(0, 1, H), 
       torch.linspace(0, 1, W), 
       indexing='ij'
   )
   # 移到相同的设备上
   y_coords = y_coords.to(heatmap.device)  # [16, 16]
   x_coords = x_coords.to(heatmap.device)  # [16, 16]
   
   # ============ 第三步：矩阵点乘求期望 ============
   # 利用广播机制，让 [32, 30, 16, 16] 乘以 [16, 16]
   # 对最后两个空间维度求和，直接得到每个通道的加权坐标
   kp_y = torch.sum(probs * y_coords, dim=(-2, -1))  # [32, 30]
   kp_x = torch.sum(probs * x_coords, dim=(-2, -1))  # [32, 30]
   
   # ============ 最后：堆叠坐标 ============
   kp = torch.stack([kp_y, kp_x], dim=-1)  # [32, 30, 2]
   print(f"标准KP形状: {kp.shape}")
   # 输出: 标准KP形状: torch.Size([32, 30, 2])
   ```
