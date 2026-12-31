---
title: "VAE, Variational AutoEncoder"
order: 0
updated: 2026-03-31
---

## AE，AutoEncoder（自编码器）

- 编码器：数据$X$压缩为低微表示$z$。
- 解码器：低维表示$z$恢复为数据$\hat{X}$。

![](/assets/aigc/VAE, Variational AutoEncoder/01.png)

## VAE, Variational Auto-Encoders（变分自编码器）

- $\hat{X}$的数据分布与$X$尽量接近


1. 用某种分布随机生成一组隐变量$Z=\{Z_1,Z_2,...,Z_k\}$
2. 用生成器将$Z$映射到一组输出$\hat{X}=\{\hat{X}_1,\hat{X}_2,...,\hat{X}_k\}$


![](/assets/aigc/VAE, Variational AutoEncoder/02.png)


直接让$\hat{X}$与$X$尽量接近存在问题：

1. “尽量接近”并没有一个确定的关于$\hat{X}$与$X$的相似度的评判标准，比如KL散度便不行，原因在于KL散度是针对两个已知的概率分布求相似度的，而$\hat{X}$与$X$的概率分布目前都是未知(只有一批采样数据没有分布表达式)
2. 经过采样出来的每一个$Z_k$，不一定对应着每一个原来的$X_k$，故最后没法直接最小化$D^2(X_k, \hat{X}_k)$

**实际实现结构**：利用两个神经网络建立两个概率密度分布模型


![](/assets/aigc/VAE, Variational AutoEncoder/03.png)


![](/assets/aigc/VAE, Variational AutoEncoder/04.png)


- 核心：假设$p(Z)$是正太分布，同时假设$p(Z|X_k)$也是正太分布。（每个采样点$X_k$获得一个专属它与$Z$的一个正太分布$p(Z|X_k)$）


1. $\mu_k = f_1(X_k)$
2. $log \sigma_k^2=f_2(X_k)$
> 拟合$log \sigma_k^2$不需要加激活函数，其可正可负，而$\sigma_k^2$必须为非负，需要激活函数处理
1. 最小化$D^2(X_k, \hat{X}_k)$
据生成的隐变量$Z$的变分概率分布$p(Z)$，还原生成原始数据的近似概率分布$p(\hat X|Z)$，称为生成器 (生成网络)


![](/assets/aigc/VAE, Variational AutoEncoder/05.png)


- 在训练的过程中，**模型为了重构得更好，会趋向于让方差为0，模型会慢慢退化成普通的AutoEncoder**，噪声不再起作用，当方差为0，模型失去了随机性，不管怎么采样都只是得到确定的结果（也就是均值，只拟合一个均值要比拟合多个要容易）。

  
  

$$\begin{align}p(Z) &= \sum_X p(Z|X)p(X) \\     &= \sum_X \mathcal{N}(0, I)p(X) \\&= \mathcal{N}(0, I) \sum_X p(X) \\&= \mathcal{N}(0, I)\end{align}$$

  - 假设所有$p(Z|X)$为标准正太分布：则$p(Z)$为标准正太分布
  
  
  ![](/assets/aigc/VAE, Variational AutoEncoder/06.png)
  
  


$$\begin{aligned}\mathcal{L}_{\mu, \sigma^2} &= \mathcal{L}_\mu + \mathcal{L}_{\sigma^2} \\\mathcal{L}_\mu &= \frac{1}{2} \sum_{i=1}^d \mu_{(i)}^2 = \frac{1}{2} \| f_1(X) \|^2 \\\mathcal{L}_{\sigma^2} &= \frac{1}{2} \sum_{i=1}^d \left( \sigma_{(i)}^2 - \log \sigma_{(i)}^2 - 1 \right)\end{aligned}$$

1. **Loss修正**$L_{\mu} = ||f_1(X_k)||$  与  $L_{\sigma^2} = ||f_2(X_k)||$$\mathcal{L}_{\mu, \sigma^2} = \frac{1}{2} \sum_{i=1}^d \left( \mu_{(i)}^2 + \sigma_{(i)}^2 - \log \sigma_{(i)}^2 - 1 \right)$其中$d$是隐变量$Z$的维度，$\mu_{(i)}^2$和$\sigma_{(i)}^2$表示一般正太分布的均值，方差向量的第$i$个分量。这个loss也可以分两部分理解：

   1. 最直接方式，添加额外的Loss(**损失的比例选取困难，选取得不好，生成的图像会比较模糊**):

   1. 通过KL散度$KL(N(\mu, \sigma^2)||N(0,I))$作为额外的Loss:
2. 重参数技巧，Reparameterization Trick

采用操作不可导，使用：


$$\frac{1}{\sqrt{2\pi\sigma^2}} \exp\left( -\frac{(z-\mu)^2}{2\sigma^2} \right) dz= \frac{1}{\sqrt{2\pi}} \exp\left[ -\frac{1}{2} \left( \frac{z-\mu}{\sigma} \right)^2 \right] d\left( \frac{z-\mu}{\sigma} \right)$$


从N(0,1)中采样后一个$\epsilon$，通过$Z=\mu + \epsilon \times \sigma$进行变换，则可以进求导操作。


- VAE本质上就是在我们常规的自编码器的基础上，对encoder的结果（在VAE中对应着计算均值的网络）加上了“高斯噪声”，使得结果decoder能够对噪声有鲁棒性；而那个额外的KL loss（目的是让均值为0，方差为1），事实上就是相当于对encoder的一个正则项，希望encoder出来的东西有零均值。
- **计算方差的网络用于动态调节噪声的强度的**。直觉上来想，当decoder还没有训练好时（重构误差远大于KL loss），就会适当降低噪声（KL loss增加），使得拟合起来容易一些（重构误差开始下降）；反之，如果decoder训练得还不错时（重构误差小于KL loss），这时候噪声就会增加（KL loss减少），使得拟合更加困难了（重构误差又开始增加），这时候decoder就要想办法提高它的生成能力了。


![](/assets/aigc/VAE, Variational AutoEncoder/07.png)

## CVAE, Conditional VAE

![](/assets/aigc/VAE, Variational AutoEncoder/08.png)

同一个类的样本都有一个专属的均值$\mu^Y$（方差不变，还是单位方差），这个$\mu^Y$让模型自己训练出来。有多少个类就有多少个正态分布，生成的时候，通过控制均值来控制生成图像的类别。


$$\mathcal{L}_{\mu, \sigma^2} = \frac{1}{2} \sum_{i=1}^d \left( (\mu_{(i)}-\mu_{(i)}^Y)^2 + \sigma_{(i)}^2 - \log \sigma_{(i)}^2 - 1 \right)$$


## VQ-VAE, Vector Quantization VAE

> VQ-VAE的作者认为，VAE的生成图片之所以质量不高，是因为图片被编码成了连续向量。而实际上，把图片编码成离散向量会更加自然。比如我们想让画家画一个人，我们会说这个是男是女，年龄是偏老还是偏年轻，体型是胖还是壮，而不会说这个人性别是0.5，年龄是0.6，体型是0.7。因此，VQ-VAE会把图片编码成离散向量，如下图所示。


![VE](/assets/aigc/VAE, Variational AutoEncoder/09.png)


![VAE](/assets/aigc/VAE, Variational AutoEncoder/10.png)


![VQ-VAE](/assets/aigc/VAE, Variational AutoEncoder/11.png)


**VQ-VAE不是一个VAE，而是一个AE。它的目的是把图像压缩成离散向量**。<strong>VQ-VAE和AE的唯一区别，就是VQ-VAE会编码出离散向量，而AE会编码出连续向量。</strong>或者换个角度说，它提供了把大图像翻译成「小图像」的方法，也提供了把「小图像」翻译成大图像的方法。这样，一个随机生成大图像的问题，就被转换成了一个等价的随机生成一个较小的「图像」的问题。有一些图像生成模型，比如PixelCNN，更适合拟合离散分布。可以用它们来完成生成「小图像」的问题，填补上VQ-VAE生成图片的最后一片空缺。

- 组成：

1. 编码器（Encoder）：将输入数据（如图像）编码为潜在表示。这部分结构类似于典型的自编码器。
2. 向量量化层：通过将编码器输出的连续潜在表示映射到预定义的离散潜在向量空间（对应图的embedding space），实现向量量化。这里的每个潜在向量都可以视作一个“词汇”元素。(对应图中将$z_e(x)$映射为$z_q(x)$ 的过程)
3. 解码器（Decoder）：接受经过量化的离散潜在表示，并生成重构的输入数据。解码器的输出通常与输入数据相似，从而实现数据重构。


---

## Reference  

1. [【机器学习】VQ-VAE（Vector Quantized Variational Autoencoder）](https://blog.csdn.net/weixin_43693967/article/details/143115155#:~:text=VQ-VAE%EF%BC%88Vector%20Quantized%20Variational%20Autoencoder%EF%BC%89%E6%98%AF%E4%B8%80%E7%A7%8D%E7%94%9F%E6%88%90%E6%A8%A1%E5%9E%8B%EF%BC%8C%E5%AE%83%E7%BB%93%E5%90%88%E4%BA%86%E5%8F%98%E5%88%86%E8%87%AA%E7%BC%96%E7%A0%81%E5%99%A8%EF%BC%88Variational,Autoencoder%2C%20VAE%EF%BC%89%E5%92%8C%E5%90%91%E9%87%8F%E9%87%8F%E5%8C%96%EF%BC%88Vector%20Quantization%EF%BC%89%E6%8A%80%E6%9C%AF%E3%80%82%20VQ-VAE%E7%9A%84%E4%B8%BB%E8%A6%81%E7%9B%AE%E7%9A%84%E5%9C%A8%E4%BA%8E%20%E9%80%9A%E8%BF%87%E7%A6%BB%E6%95%A3%E6%BD%9C%E5%9C%A8%E5%8F%98%E9%87%8F%E8%BF%9B%E8%A1%8C%E6%95%B0%E6%8D%AE%E7%94%9F%E6%88%90%EF%BC%8C%E4%BB%8E%E8%80%8C%E6%8F%90%E9%AB%98%E7%94%9F%E6%88%90%E6%A0%B7%E6%9C%AC%E7%9A%84%E8%B4%A8%E9%87%8F%E5%92%8C%E5%A4%9A%E6%A0%B7%E6%80%A7%E3%80%82)
2. [万字长文【VQ-VAE】原理与代码精讲](https://zhuanlan.zhihu.com/p/1936079331173590761)
3. [轻松理解 VQ-VAE：首个提出 codebook 机制的生成模型](https://zhuanlan.zhihu.com/p/633744455)
