---
title: "Loss Function"
order: 6
updated: 2025-02-22
---

## Structure Similarity Index Measure，SSIM(结构衡量指标)

refer:https://zhuanlan.zhihu.com/p/399215180

结构相似指标可以衡量图片的失真程度，也可以衡量两张图片的相似程度。与MSE和PSNR衡量绝对误差不同，SSIM是感知模型，即更符合人眼的直观感受。

SSIM 主要考量图片的三个关键特征：**亮度（Luminance）, 对比度（Contrast）, 结构 (Structure**

$\text{SSIM}(x, y) = l(x, y)^\alpha \cdot c(x, y)^\beta \cdot s(x, y)^\gamma$，

SSIM的**取值范围[-1, 1],** 具有对称性，边界性，唯一最大性（当且仅当x=y时SSIM=1），是一种距离公式。

- **亮度（Luminance）**

  - 亮度以**平均灰度**衡量，通过平均所有像素的值得到
  - $\mu_x = \frac{1}{N}\sum^N_{i=1}x_i$
  - $l(x, y) = \frac{2\mu_x \mu_y + c_1}{\mu_x^2 + \mu_y^2 + c_1}$
- **对比度（Contrast）**

  - 通过**灰度标准差**来衡量
  - $\sigma_x=(\frac{1}{N-1}\sum^N_{i=1}(x_i-\mu_x)^2)^{\frac{1}{2}}$
  - $c(x, y) = \frac{2\sigma_x \sigma_y + c_2}{\sigma_x^2 + \sigma_y^2 + c_2}$
- **结构 (Structure)**

  - 结构对比比较的是经过归一化后$(x−μ_x)/σ_x$与$(y−μ_y)/σ_y$的比较, 即可以用相关性系数衡量
  - $s(x, y) = \frac{\sigma_{xy} + c_3}{\sigma_x \sigma_y + c_3}$，$\sigma_x\sigma_y=\frac{1}{N-1}\sum^N_{i=1}(x_i-\mu_x)(y_i-\mu_y)$
- $c_1$常量避免$l(x, y)$的值接近0时不稳定。$c_2$, $c_3$同。
- $c_1 = (K_1 L)^2$，$c_2 = (K_2 L)^2$，$c_3 = c_2 / 2$。经验常取$K_1 = 0.01$，$K_2 = 0.03$，$L$像素动态取值范围$L = 2^{\text{bits per pixel}} - 1$(**Bits per pixel (bpp)** 是指每个像素占用的位数，用于表示图像中每个像素的颜色信息。位数越多，颜色精度越高。)
- $\alpha$，$\beta$，$\gamma$分别代表了不同特征在SSIM衡量中的占比，当都为1时，有：$\text{SSIM}(x, y) = \frac{(2\mu_x \mu_y + C_1)(2\sigma_{xy} + C_2)}{(\mu_x^2 + \mu_y^2 + C_1)(\sigma_x^2 + \sigma_y^2 + C_2)}$
- **Mean SSIM, MSSIM**实际计算时候经常以一个一个窗口计算SSIM然后求平均。当用一个一个block去计算平均值，标准差，协方差时，这种方法容易造成 blocking artifacts（视觉失真）, 所以在计算MSSIM时，会使用到 circular-symmetric Gaussian weighting function圆对称的高斯加权公式$w=w_i|i=1,2,..,N$，标准差为1.5，和为1来估计剧本平均值，标准差，协方差。圆对称的高斯加权公式用于计算在二维平面上某一点的权重：

  - **公式**：$G(x, y) = \frac{1}{2\pi\sigma^2} \exp\left(-\frac{x^2 + y^2}{2\sigma^2}\right)$
  - **说明**：$(x,y)$是图像或信号中的坐标，$σ$是标准差，控制高斯函数的宽度。
  - **特性**
  
    - **圆对称性**：函数值仅取决于到中心点的距离$r = \sqrt{x^2 + y^2}$，与方向无关。
    - **高斯分布**：函数值随距离中心点的增加而指数衰减。
    - **归一化**：函数在整个平面上的积分为1，确保加权后的信号或图像能量不变。
- **SSIM Dissimilarity，SSIMD**$SSIMD=(1-SSIM)/2$范围[0，1]，越大越不相识。

## Peak Signal-to-Noise Ratio，PSNR(峰值信噪比)

PSNR是基于MSE定义，对给定一个大小为m\*n的原始图像I和对其添加噪声后的噪声图像K，其MSE可定义为：


$$\text{MSE} = \frac{1}{mn} \sum_{i=0}^{m-1} \sum_{j=0}^{n-1} [I(i, j) - K(i, j)]^2$$


PSNR为：


$$\text{PSNR} = 10 \cdot \log_{10} \left( \frac{\text{MAX}_I^2}{\text{MSE}} \right) = 20 \cdot \log_{10} \left( \frac{\text{MAX}_I}{\sqrt{\text{MSE}}} \right)$$


其中$\text{MAX}_I$为图像像素可取到的最大值，PSNR的单位为dB，**若每个像素由8位二进制表示，则其值为2^8-1=255**。但注意这是针对灰度图像的计算方法，若是彩色图像，通常可以由计算RGB图像三个通道每个通道的MSE值再求平均值，进而求PSNR。

**PSNR值越大，表示图像的质量越好**，一般来说：

1. 高于40dB：说明图像质量极好(即非常接近原始图像)
2. 30—40dB：通常表示图像质量是好的(即失真可以察觉但可以接受)
3. 20—30dB：说明图像质量差
4. 低于20dB：图像质量不可接受

## Scale-invariant loss(尺度不变深度损失)


##  Asymmetric Loss (ASL)
