---
title: "线性代数"
lastUpdated: "2026-02-23"
---

## 奇异值分解

[ref][Python机器学习笔记：奇异值分解（SVD）算法](https://www.cnblogs.com/wj-1314/p/10304676.html)

### SVD的理论描述

奇异值分解(Singular Value Decomposition，以下简称SVD)是在机器学习领域广泛应用的算法，它不光可以用于降维算法中的特征分解，还可以用于推荐系统，以及自然语言处理等领域。是很多机器学习算法的基石。

- **特征值与特征向量**


$$Ax = \lambda x$$


其中$A$是一个$n\times n$的矩阵，$x$是$n$维向量。

SVD也是对矩阵进行分解，但是和特征分解不同，SVD并不要求要分解的矩阵为方阵。假设我们的矩阵$A$是一个$m\times n$的矩阵，那么我们定义矩阵$A$的SVD为：


$$A = U\varSigma V^{T}$$


其中$U$是一个$m\times m$的矩阵， $\varSigma$是一个$m\times n$的矩阵，除了主对角线上的元素以外全为0，主对角线上的每个元素都称为奇异值，$V$是一个$n\times n$的矩阵。$U$和$V$都是酉矩阵，即满足$UU^{T}=I$，$VV^{T}=I$。

那么我们如何求出SVD分解后的$U$，$\varSigma$，$V$这三个矩阵呢？

如果我们将$A$的转置和$A$做矩阵乘法，那么会得到$m\times m$的一个方阵 。既然$A$是方阵，那么我们就可以进行特征分解，得到的特征值和特征向量满足下式：


$$AA^{T}v_{i}=\lambda v_{i}$$


这样我们就可以得到矩阵$AA^{T}$的$m$个特征值和对应的$m$个特征向量$v$了。将$A$的所有特征向量张成一个$m\times m$的矩阵$U$，则$AA^{T}=U\varLambda  U^{T}$，这里$U$就是我们SVD公式里面的$U$矩阵了。一般我们将$U$中的每个特征向量叫做$A$的左奇异向量。同样，对于$A^{T}A$，可以求得$n$个特征向量，将特征向量张成一个$n\times n$的矩阵$V$，称为右奇异向量。下求矩阵$\varSigma$，注意到                


$$A = U\varSigma V^{T}\Longrightarrow AV = U\varSigma V^{T}V\Longrightarrow AV = U\varSigma \Longrightarrow  Av_{i} = \sigma _{i}u_{i} \Longrightarrow  \sigma _{i}=Av_{i}/u_{i}$$


$$A = U\varSigma V^{T}\Longrightarrow AV = U\varSigma V^{T}V\Longrightarrow AV = U\varSigma \Longrightarrow  Av_{i} = \sigma _{i}u_{i} \Longrightarrow  \sigma _{i}=Av_{i}/u_{i}                A = U\varSigma V^{T}\Longrightarrow AV = U\varSigma V^{T}V\Longrightarrow AV = U\varSigma \Longrightarrow  Av_{i} = \sigma _{i}u_{i} \Longrightarrow  \sigma _{i}=Av_{i}/u_{i}$$


由：    


$$A = U\varSigma V^{T}\Longrightarrow A^{T} = V\varSigma ^{T} U^{T}\Longrightarrow AA^{T} = U\varSigma V^{T}V\varSigma ^{T} U^{T}\Longrightarrow AA^{T} = U\varSigma \varSigma ^{T} U^{T}$$


$$A = U\varSigma V^{T}\Longrightarrow A^{T} = V\varSigma ^{T} U^{T}\Longrightarrow AA^{T} = U\varSigma V^{T}V\varSigma ^{T} U^{T}\Longrightarrow AA^{T} = U\varSigma \varSigma ^{T} U^{T}                A = U\varSigma V^{T}\Longrightarrow A^{T} = V\varSigma ^{T} U^{T}\Longrightarrow AA^{T} = U\varSigma V^{T}V\varSigma ^{T} U^{T}\Longrightarrow AA^{T} = U\varSigma \varSigma ^{T} U^{T}$$


同理有$A^{T}A = V\varSigma ^{T} \varSigma V^{T}$，可以看出$AA^{T}$的特征值矩阵$\varLambda$等于奇异值矩阵$\varSigma$的平方，也就是说特征值和奇异值满足如下关系：


$$\sigma _{i}=\sqrt{\lambda _{i}}$$

$\sigma _{i}=\sqrt{\lambda _{i}}                \sigma _{i}=\sqrt{\lambda _{i}}$

因此可以直接通过求$AA^{T}$或$A^{T}A$的特征值取平方根来求奇异值。需要注意的是：这里的$\varSigma \varSigma ^{T}$和$\varSigma ^{T} \varSigma$在矩阵的角度上来讲，他们是不相等的，因为他们的维度不同$\varSigma \varSigma ^{T}\in R_{m\times m}$，而 $\varSigma ^{T} \varSigma \in R_{n\times n}$，但是他们在主对角线的奇异值是相等的，即有：


$$\varSigma \varSigma ^T=\left[ \begin{matrix}                \sigma _{1}^{2}&                0&                0&                0\\                0&                \sigma _{2}^{2}&                0&                0\\                0&                0&                \ddots&                0\\                0&                0&                0&                \ddots\\                \end{matrix} \right] _{m\times m}\,\,\varSigma ^T\varSigma =\left[ \begin{matrix}                \sigma _{1}^{2}&                0&                0&                0\\                0&                \sigma _{2}^{2}&                0&                0\\                0&                0&                \ddots&                0\\                0&                0&                0&                \ddots\\                \end{matrix} \right] _{n\times n}$$


### SVD的几何层面理解

对于任意的$2\times2$矩阵，通过 SVD 可以将一个互相垂直的网络（orthogonal grid）变换到另外一个互相垂直的网络。首先，选择两个互相正交的单位向量$v_{1}$和$v_{2}$，向量$Mv_{1}$和$Mv_{2}$正交。

![向量位置示意图](assets/Iofsb7lvHoCU0mxn9iLcvlggnWc.png)

$u_{1}$和$u_{2}$分别表示$Mv_{1}$和$Mv_{2}$的单位向量，则$\sigma_{1}u_{1}=Mv_{1}$和$\sigma_{2}u_{2}=Mv_{2}$，$\sigma_{1}$和$\sigma_{2}$分别表示这不同方向向量上的模，也称为作为矩阵$M$的奇异值。

![向量位置示意图](assets/GpSLbioJXooKeLxkdCjcrXmln4c.png)

我们现在可以简单描述下经过$M$线性变换后的向量$x$的表达形式。由于向量\$v\_{1}$和$v\_{2}\$是正交的单位向量，我们可以得到如下式子：            


$$x = (v_{1}\cdot x)v_{1} +  (v_{2}\cdot x)v_{2}$$

$x = (v_{1}\cdot x)v_{1} +  (v_{2}\cdot x)v_{2}                 x = (v_{1}\cdot x)v_{1} +  (v_{2}\cdot x)v_{2}$

由此，


$$\begin{aligned} Mx &= (v_{1}\cdot x)Mv_{1} + (v_{2}\cdot x)Mv_{2} \\ Mx &= (v_{1}\cdot x)\sigma_{1} v_{1} + (v_{2}\cdot x)\sigma_{2} v_{2} \end{aligned}$$


向量内积可以用向量的转置来表示，如下所示：


$$v\cdot x = v^{T}x$$

$v\cdot x = v^{T}x                v\cdot x = v^{T}x$

则：


$$\begin{aligned} Mx &= v^{T}x\sigma_{1} v_{1} + v^{T}x\sigma_{2} v_{2} \\ M &= v^{T}\sigma_{1} v_{1} + v^{T}\sigma_{2} v_{2} \end{aligned}$$


上述的式子经常表示为：


$$M = U\varSigma V^{T}$$

$M = U\varSigma V^{T}                M = U\varSigma V^{T}$

### SVD的性质

对于奇异值，它和我们特征分解中的特征值类似，在奇异值矩阵中也是按照从大到小排列，而且奇异值的减少特别的块，在很多情况下，前10%甚至1%的奇异值的和就占了全部的奇异值之和的99%以上的比例。也就是说，我们可以用最大的k个奇异值和对应的左右奇异值向量来近似描述矩阵。也就是说:


$$A_{m\times n} = U_{m\times m}\varSigma _{m\times n}V^{T}_{n\times n}\approx U_{m\times k}\varSigma _{k\times k}V^{T}_{k\times n}$$


$$A_{m\times n} = U_{m\times m}\varSigma _{m\times n}V^{T}_{n\times n}\approx U_{m\times k}\varSigma _{k\times k}V^{T}_{k\times n}                A_{m\times n} = U_{m\times m}\varSigma _{m\times n}V^{T}_{n\times n}\approx U_{m\times k}\varSigma _{k\times k}V^{T}_{k\times n}$$


其中$k$要比$n$小很多，也就是一个大的矩阵$A$可以用三个小的矩阵来表示。由于奇异值的特点就是衰减特别快，也就是说仅仅有前几个奇异值特别大，后面的值都很小，这一点可以用于数据压缩和去噪，PCA降维，也可以用于推荐算法，将用户和喜好对应的矩阵分解，进而得到隐含的用户需求来做推荐。

### SVD的应用

- **矩阵近似值**

奇异值分解在统计中的主要应用为主成分分析（PCA），一种数据分析方法，用来找出大量数据中所隐含的“模式”，PCA算法的作用是把数据集映射到低维空间中去。数据集的特征值（在SVD中用奇异值表征）按照重要性排列，降维的过程就是舍弃不重要的特征向量的过程，而剩下的特征向量组成的空间即为降维后的空间。

在PCA降维中，需要找到样本协方差矩阵$X^{T}X$的最大的$d$个特征向量，然后用这最大的$d$个特征向量张成的矩阵来做低维投影降维。可以看出，在这个过程中需要先求出协方差矩阵$X^{T}X$，当样本数多，样本特征数也多的时候，这个计算量是很大的。

注意到SVD也可以得到协方差矩阵$X^{T}X$最大的$d$个特征向量张成的矩阵，但是SVD有个好处，有一些SVD的实现算法可以不先求出协方差矩阵$X^{T}X$，也能求出我们的右奇异矩阵$V$。也就是说，我们的 PCA算法可以不用做特征分解，而是做 SVD来完成。这个方法在样本量很大的时候很有效。实际上，scikit-learn 算法的背后真正的实现就是SVD，而不是我们认为的暴力特征分解。

另一方面，注意到PCA仅仅使用了我们SVD的右奇异矩阵，没有使用左奇异矩阵，那么左奇异矩阵有什么用呢？

假设我们拿的样本是$m\times n$的矩阵$X$，如果我们通过SVD找到 矩阵$X^{T}X$最大的$d$个特征向量张成的$m\times d$维矩阵$U$，则我们如果进行如下处理：


$$X'_{d\times n}=U^{T}_{d\times m}X_{m\times n}$$

$X'_{d\times n}=U^{T}_{d\times m}X_{m\times n}                X'_{d\times n}=U^{T}_{d\times m}X_{m\times n}$

可以得到一个$d\times n$的矩阵$X'$，这个矩阵和我们原来的$m\times n$维样本矩阵$X$相比，行数从$m$减到了$d$，可见对行数进行了压缩，也就是说，**左奇异矩阵可以用于行数的压缩。相对的，右奇异矩阵可以用于列数集特征维度的压缩，也就是我们的PCA降维**。例如，我们搜集的数据中总是存在噪声：无论采用的设备多精密，方法有多好，总是会存在一些误差的。大的奇异值对应了矩阵中的主要信息的话，运用SVD进行数据分析，提取其中的主要部分的话，还是相当合理的。

- **求伪逆**

奇异值分解可以被用来计算矩阵的伪逆，若矩阵$M$的奇异值分解为$M = U\varSigma V^{T}$，那么$M$的伪逆为：$M^{+} = V\varSigma ^{+}U^{T}$。

其中$\varSigma ^{+}$是$\varSigma$的伪逆，并将其主对角线上每个非零元素都求导数之后再转置得到的。求伪逆通常用来求解线性最小平方，最小二乘法问题。

- **在数据表达上的应用**

下面我们来看一个奇异值分解在数据表达上的应用，假设我们有如下一张15$\times$25的图像数据，如下左图所示，该图像主要由下面三部分构成下右图：


![图像数据图](assets/PpunbHd0hoFw88xrAPQceAk3n8c.png)


![图像分解图](assets/JVIebbP9SoFVHBx3Kjkc6X7RnHs.png)


我们将图像表示为 15\*25 的矩阵，矩阵的元素对应着图像不同像素，如果像素是白色的话，就取1，黑色的话就取0，我们得到了一个具有 375个元素的矩阵，如所示： 


$$M=\left[\begin{array}{lllllllllllllll}                1 & 1 & 1 & 1 & 1 & 1 & 1 & 1 & 1 & 1 & 1 & 1 & 1 & 1 & 1 \\                1 & 1 & 1 & 1 & 1 & 1 & 1 & 1 & 1 & 1 & 1 & 1 & 1 & 1 & 1 \\                1 & 1 & 1 & 1 & 1 & 1 & 1 & 1 & 1 & 1 & 1 & 1 & 1 & 1 & 1 \\                1 & 1 & 1 & 1 & 1 & 1 & 1 & 1 & 1 & 1 & 1 & 1 & 1 & 1 & 1 \\                1 & 1 & 1 & 1 & 1 & 1 & 1 & 1 & 1 & 1 & 1 & 1 & 1 & 1 & 1 \\                1 & 1 & 0 & 0 & 0 & 0 & 0 & 0 & 0 & 0 & 0 & 0 & 0 & 1 & 1 \\                1 & 1 & 0 & 0 & 0 & 0 & 0 & 0 & 0 & 0 & 0 & 0 & 0 & 1 & 1 \\                1 & 1 & 0 & 0 & 0 & 0 & 0 & 0 & 0 & 0 & 0 & 0 & 0 & 1 & 1 \\                1 & 1 & 0 & 0 & 0 & 1 & 1 & 1 & 1 & 1 & 0 & 0 & 0 & 1 & 1 \\                1 & 1 & 0 & 0 & 0 & 1 & 1 & 1 & 1 & 1 & 0 & 0 & 0 & 1 & 1 \\                1 & 1 & 0 & 0 & 0 & 1 & 1 & 1 & 1 & 1 & 0 & 0 & 0 & 1 & 1 \\                1 & 1 & 0 & 0 & 0 & 1 & 1 & 1 & 1 & 1 & 0 & 0 & 0 & 1 & 1 \\                1 & 1 & 0 & 0 & 0 & 1 & 1 & 1 & 1 & 1 & 0 & 0 & 0 & 1 & 1 \\                1 & 1 & 0 & 0 & 0 & 1 & 1 & 1 & 1 & 1 & 0 & 0 & 0 & 1 & 1 \\                1 & 1 & 0 & 0 & 0 & 1 & 1 & 1 & 1 & 1 & 0 & 0 & 0 & 1 & 1 \\                1 & 1 & 0 & 0 & 0 & 1 & 1 & 1 & 1 & 1 & 0 & 0 & 0 & 1 & 1 \\                1 & 1 & 0 & 0 & 0 & 1 & 1 & 1 & 1 & 1 & 0 & 0 & 0 & 1 & 1 \\                1 & 1 & 0 & 0 & 0 & 0 & 0 & 0 & 0 & 0 & 0 & 0 & 0 & 1 & 1 \\                1 & 1 & 0 & 0 & 0 & 0 & 0 & 0 & 0 & 0 & 0 & 0 & 0 & 1 & 1 \\                1 & 1 & 0 & 0 & 0 & 0 & 0 & 0 & 0 & 0 & 0 & 0 & 0 & 1 & 1 \\                1 & 1 & 1 & 1 & 1 & 1 & 1 & 1 & 1 & 1 & 1 & 1 & 1 & 1 & 1 \\                1 & 1 & 1 & 1 & 1 & 1 & 1 & 1 & 1 & 1 & 1 & 1 & 1 & 1 & 1 \\                1 & 1 & 1 & 1 & 1 & 1 & 1 & 1 & 1 & 1 & 1 & 1 & 1 & 1 & 1 \\                1 & 1 & 1 & 1 & 1 & 1 & 1 & 1 & 1 & 1 & 1 & 1 & 1 & 1 & 1 \\                1 & 1 & 1 & 1 & 1 & 1 & 1 & 1 & 1 & 1 & 1 & 1 & 1 & 1 & 1                \end{array}\right]$$


如果我们对矩阵$M$进行奇异值分解以后，得到的奇异值分别是：


$$\begin{aligned} \sigma _{1} & =14.72 \\ \sigma _{2} & =5.22 \\ \sigma _{3} & =3.31 \end{aligned}$$


矩阵$M$就可以表示成：


$$M=\mathbf{u}_1 \sigma_1 \mathbf{v}_1^{\top}+\mathbf{u}_2 \sigma_2 \mathbf{v}_2^{\top}+\mathbf{u}_3 \sigma_3 \mathbf{v}_3^{\top}$$


$$M=\mathbf{u}_1 \sigma_1 \mathbf{v}_1^{\top}+\mathbf{u}_2 \sigma_2 \mathbf{v}_2^{\top}+\mathbf{u}_3 \sigma_3 \mathbf{v}_3^{\top}                M=\mathbf{u}_1 \sigma_1 \mathbf{v}_1^{\top}+\mathbf{u}_2 \sigma_2 \mathbf{v}_2^{\top}+\mathbf{u}_3 \sigma_3 \mathbf{v}_3^{\top}$$


$v_{i}$具有 15个元素， $u_{i}$具有 25 个元素，$\sigma _{i}$对应不同的奇异值，如上图所示，我们就可以用123个元素来表示具有375个元素的图像数据了。

- **降噪（noise reduction）**

前面例子的奇异值都不为零，或者都还算比较大，下面我们来探索一下拥有零或者非常小的奇异值的情况。通常来讲，大的奇异值对应的部分会包含更多的信息。比如，我们有一张扫描，带有噪声的图像，如下图所示：

![图像数据图](assets/SqX7bjKCQomS8SxemUlcp1JEn7d.png)

我们采用跟实例二相同的处理方式处理该扫描图像，得到图像矩阵的奇异值：


$$\begin{aligned} \sigma _{1} & =14.15 \\ \sigma _{2} & =4.67 \\ \sigma _{3} & =3.00 \\ \sigma _{4} & =0.21 \\ \sigma _{5} & =0.19 \\ & \ldots \\ \sigma _{15} & =0.05 \end{aligned}$$


很明显，前面三个奇异值远远比后面的奇异值要大，这样矩阵 M 的分解方式就可以如下：


$$M=\mathbf{u}_1 \sigma_1 \mathbf{v}_1^{\top}+\mathbf{u}_2 \sigma_2 \mathbf{v}_2^{\top}+\mathbf{u}_3 \sigma_3 \mathbf{v}_3^{\top}$$


$$M=\mathbf{u}_1 \sigma_1 \mathbf{v}_1^{\top}+\mathbf{u}_2 \sigma_2 \mathbf{v}_2^{\top}+\mathbf{u}_3 \sigma_3 \mathbf{v}_3^{\top}                   M=\mathbf{u}_1 \sigma_1 \mathbf{v}_1^{\top}+\mathbf{u}_2 \sigma_2 \mathbf{v}_2^{\top}+\mathbf{u}_3 \sigma_3 \mathbf{v}_3^{\top}$$


经过奇异值分解后，我们得到了一张降噪后的图像。               

![降噪前后对比图](assets/IDHIbpJiNoOXuNxGwmPcJQSYnHd.png)

## 矩阵&向量的求导方法

**本质**：函数中的每个分量分别对变元中的每个元素逐个求偏导，只不过写成了向量、矩阵形式而已。

![](assets/Gu1TbigfDoBkmqx9Qp3cr5GBnEg.png)

### 因变量为标量，自变量为向量

$y=f(X),\  y=f(x_{1},x_{2},...,x_{n})$,对$X$求导得：


$$\dfrac{\partial y}{\partial X}=(\dfrac{\partial y}{\partial x_{1}},\dfrac{\partial y}{\partial x_{2}},\dfrac{\partial y}{\partial x_{3}},...,\dfrac{\partial y}{\partial x_{n}})$$


$y=a^{T}X, y=\sum_{i=1}^n a_i x_i$,由$\dfrac{\partial y}{\partial x_{i}}=a_i$，对$X$求导得：


$$\dfrac{\partial y}{\partial X}=(a_1,a_2,...,a_n)=a$$


### 因变量为标量，自变量为矩阵

定义导数：$\dfrac{\partial f}{\partial X}=[\dfrac{\partial f}{\partial x_{ij}}]$

微分：      


$$d f=\sum_{i=1}^m \sum_{j=1}^n \frac{\partial f}{\partial x_{i j}} d x_{i j}=\operatorname{tr}\left(\frac{\partial f}{\partial X}^T d X\right)$$


$$d f=\sum_{i=1}^m \sum_{j=1}^n \frac{\partial f}{\partial x_{i j}} d x_{i j}=\operatorname{tr}\left(\frac{\partial f}{\partial X}^T d X\right)        d f=\sum_{i=1}^m \sum_{j=1}^n \frac{\partial f}{\partial x_{i j}} d x_{i j}=\operatorname{tr}\left(\frac{\partial f}{\partial X}^T d X\right)$$


其中$tr(A^T B)= \sum_{i,j}A_{i,j}B_{i,j}$为矩阵内积。

矩阵微分的运算法则：


$$d(X\pm Y)=dX\pm dY$$

$d(X\pm Y)=dX\pm dY        d(X\pm Y)=dX\pm dY$


$$d(XY)=(dX)Y + XdY$$

$d(XY)=(dX)Y + XdY        d(XY)=(dX)Y + XdY$


$$d(X^T) = (dX)^T$$

$d(X^T) = (dX)^T        d(X^T) = (dX)^T$


$$d(X^{-1})=-X^{-1}dXX^{-1}$$

$d(X^{-1})=-X^{-1}dXX^{-1}        d(X^{-1})=-X^{-1}dXX^{-1}$

由 


$$XX^{-1}=I, d(XX^{-1})=0\Rightarrow dXX^{-1} + XdX^{-1}=0\Rightarrow d(X^{-1})=-X^{-1}dXX^{-1}$$


$$XX^{-1}=I, d(XX^{-1})=0\Rightarrow dXX^{-1} + XdX^{-1}=0\Rightarrow d(X^{-1})=-X^{-1}dXX^{-1}        XX^{-1}=I, d(XX^{-1})=0\Rightarrow dXX^{-1} + XdX^{-1}=0\Rightarrow d(X^{-1})=-X^{-1}dXX^{-1}$$


### 因变量为向量，自变量为向量

$Y=\left(y_1, y_2, y_3, \ldots, y_m\right), \quad X=\left(x_1, x_2, x_3, \ldots, x_n\right)$，对$X$求导得：


$$\frac{\partial Y}{\partial X}=\left[\begin{array}{ccccc}        \frac{\partial y_1}{\partial x_1} & \frac{\partial y_1}{\partial x_2} & \frac{\partial y_1}{\partial x_3} & \cdots & \frac{\partial y_1}{\partial x_n} \\        \vdots & \vdots & \vdots & \ddots & \vdots \\        \frac{\partial y_m}{\partial x_1} & \cdots & \cdots & \cdots & \frac{y_m}{x_n}        \end{array}\right]$$


以$Y=WX$为例，$Y\in R_{m\times 1}$，$X\in R_{n\times 1}$，$W\in R_{m\times n}$


$$\begin{aligned} & \because Y=W X=\left[\begin{array}{ccc} w_{1,1} & \cdots & w_{1, n} \\ \vdots & \cdots & \vdots \\ w_{m, 1} & \cdots & w_{m, n} \end{array}\right]\left[\begin{array}{c} x_1 \\ x_2 \\ \vdots \\ x_n \end{array}\right]=\left[\begin{array}{c} w_{1,1} x_1+\cdots+w_{1, n} x_n \\ \vdots \\ w_{m, 1} x_1+\cdots+w_{m, n} x_n \end{array}\right]=\left[\begin{array}{c} y_1 \\ y_2 \\ \vdots \\ y_m \end{array}\right] \\ & \therefore y_i=\sum_{k=0}^n w_{i, k} x_k \\ & \therefore \frac{\partial y_i}{\partial x_j}=w_{i, j} \\ & \therefore \frac{\partial Y}{\partial X}=\left[\begin{array}{ccc} w_{1,1} & \cdots & w_{n, 1} \\ \vdots & \cdots & \vdots \\ w_{m, 1} & \cdots & w_{m, n} \end{array}\right]=W \end{aligned}$$


## 酉矩阵

        $A^{T}$:矩阵$A$的转置；

        $A^{H}$:矩阵$A$的共轭转置，先将每个元素取共轭复数而后再转置。

        Hermite阵：矩阵$H$中$h_{ij}= \bar{h}_{ji}$

        自共轭矩阵：矩阵本身先转置再把矩阵中每个元素取共轭得到的矩阵。

        定义：若$n$阶复矩阵$A$满足:


$$A^{H}A=AA^{H}=E$$


        则称$A$为酉矩阵，$A \in U^{n \times n}$。

        设$A\in C^{n \times n}$，则是$A$酉矩阵的充要条件是$A$的$n$个列（或行）向量是标准正交向量组。

### 酉矩阵性质

1.  $A^{-1}=A^H \in U^{n \times n}$
2.  $|\operatorname{det} A|=1$
3.  $A^T \in U^{n \times n}$
4.  $A B, B A \in U^{n \times n}$ ，其中 $B \in U^{n \times n}$ 
5. 酉矩阵的特征值的模为1
6. 标准正交基到标准正交基的过渡矩阵是酉矩阵

### 酉矩阵变换

设$V$是$n$维酉空间，$\mathscr{A}$是$V$的线性变换，若$\forall \alpha, \beta \in V$都有  


$$(\mathscr{A}(\alpha), \mathscr{A}(\beta))=(\alpha, \beta)$$

$(\mathscr{A}(\alpha), \mathscr{A}(\beta))=(\alpha, \beta)    (\mathscr{A}(\alpha), \mathscr{A}(\beta))=(\alpha, \beta)$

## 旋转矩阵

![](assets/JqLRbz3AyoUFsvxFFjCcaBEunuh.png)
