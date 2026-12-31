---
title: "逻辑回归（Logistics Regression, LR）"
order: 0
updated: 2024-09-09
---

逻辑回归模型能够综合利用用户、物品、上下文等多种不同的特征，生成较全面的推荐结果。相比协同过滤和矩阵分解利用用户和物品相似度进行推荐，逻辑回归将推荐问题看成一个分类问题，通过预测正样本的概率对物品进行排序。 这里的正样本可以是用户点击了某商品，也可以是用户观看了某视频，均是推荐系统希望用户产生的正反馈行为。 因此，逻辑回归模型将推荐问题转换成了一个点击率（Click Through Rate, CTR）预估问题。

## **逻辑回归步骤**

-  将用户年龄、性别、物品属性、物品描述、 当前时间、 当前地点等特征转换成数值型特征向量$\boldsymbol x=(x_{1},x_{2},...,x_{n})$。
-  通过为各特征赋予相应的权重$(w_1,w_2,...,w_{n+1})$，来表示各特征的重要性差异，将各特征进行加权求和，得到$\boldsymbol x^T\boldsymbol w$。
- 将加权和输入sigmoid函数：

$$\begin{equation}f_{\boldsymbol w}(\boldsymbol x)=\frac1{1+e^{-(\boldsymbol x^T \boldsymbol w+b)}}\end{equation}$$

-  

## **逻辑回归模型**

 对于一个输入样本$\boldsymbol x$，预测结果为正样本（类别1）和负样本（类别0）的概率:


$$\begin{equation}\begin{cases}P(y=1|\boldsymbol x;\boldsymbol w)=f_{\boldsymbol w}(\boldsymbol x)\\P(y=0|\boldsymbol x;\boldsymbol w)=1-f_{\boldsymbol w}(\boldsymbol x)\end{cases}\end{equation}$$


$$\begin{equation}P(y|\boldsymbol x;\boldsymbol w)=\left(f_{\boldsymbol w}(\boldsymbol x)\right)^y(1-f_{\boldsymbol w}(\boldsymbol x))^{1-y}\end{equation}$$


由极大似然估计的原理可写出逻辑回归的目标函数:


$$\begin{equation}L(\boldsymbol w)=\prod_{i=1}^mP(y^i|\boldsymbol x^i;\boldsymbol w)\end{equation}$$


$$\begin{equation}\begin{gathered}J(\boldsymbol {w})=-\frac{1}{m}l(\boldsymbol {w})=-\frac{1}{m}logL(\boldsymbol {w}) \\=-\frac{1}{m}(\sum_{i=1}^{m}(y^{i}\mathrm{log}f_{\boldsymbol w}(\boldsymbol x^{i})+(1-y^{i})\mathrm{log}(1-f_{\boldsymbol w}(\boldsymbol x^{i}))) \end{gathered}\end{equation}$$


## **逻辑回归的优势与局限性**

### **优势**

- 数学含义上的支撑；

逻辑回归作为广义线性模型的一种，它的假设是因变量$y$服从伯努利分布。那么在CTR预估这个问题上，点击"事件是否发生就是模型的因变量$y$， 而用户是否点击广告是一个经典的掷偏心硬币问题。 因此， CTR模型的因变量显然应该服从伯努利分布。 所以，采用逻辑回归作为CTR模型是符合点击这一事件的物理意义的。

- 可解释性强；

使用各特征的加权和是为了综合不同特征对CTR的影响，而不同特征的重要程度不一样，所以为不同特征指定不同的权重代表不同特征的重要程度。

- 工程化的需要。

在互联网公司每天动辄TB级别的数据面前，模型的训练开销和在线推断效率显得异常重要。 在GPU尚未流行的2012年之前，逻辑回归模型凭借其易于并行化、模型简单、训练开销小等特点，占据着工程领域的主流。

- 记忆强

LR的特点就是强于记忆，只要评分卡足够大 (比如几千亿项)，它能够记住历史上的发生过的所有模式 (i.e,特征及其组合)。

### **局限性**

- 表达能力不强，无法进行特征交叉、特征筛选等一系列较为高级的操作，因此不可避免地造成信息的损失。
- 所有的模式，都依赖人工输入。所以在推荐模型的LR时代，特征工程既需要创意，同时也是一项体力活。
-  LR本身并不能够发掘出新模式，它只负责评估各模式的重要性。这个重要性是通过大量的历史数据拟合得到的。
- LR强于记忆，弱于扩展。

**不发掘新模式，反之它能够通过”正则”(Regularization)，剔除一些得分较低的罕见模式，既避免过拟合，又降低了评分卡的规模。**
