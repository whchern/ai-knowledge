---
title: "Ensembles"
order: 23
updated: 2024-11-13
---

## Boosting/串行集成学习方法

![](/assets/TUu6b09HMopMlGxDuoSc5GVqn1f.png)

![](/assets/YcqTb5dEpouFZYxdkYKc9N8DnTd.png)

### AdaBoost算法

### GBDT梯度提升树

### XGBoost

### LightGBM

## Bagging/并行集成学习方法

![](/assets/OECyboNBQoF1QExs5SqcVsTYnvb.png)

### Deep Ensembles(DEns)

通过使用不同的参数初始化独立训练NN M次来获得M种不同的参数设置。


$$p(u|x,\mathcal{D})=\mathbb{E}_{\theta|\mathcal{D}}[p(u|x,\theta)]\approx\bar{p}(u|x)=\frac{1}{M}\sum_{j=1}^{M}p(u|x,\hat{\theta}_{j})$$


### Snapshot ensembles(SEns)

Snapshot ensembles目的是执行BMA(Bayesian model average)时，与标准NN训练相比，不会产生任何额外训练成本。区别于Deep Ensembles训练M个不同的网络，Snapshot ensembles是收敛到M个不同的局部最优值，与标准NN训练相比没有额外训练成本。

![](/assets/XT7ybU68VoeRwPxFsjdc0p9xnhf.png)

1. 标准NN训练模式，并且设置学习率逐步降低；
2. 在收敛到局部最小值，记录此时的NN参数后，突然增加学习率，使算法逃逸当前局部最小值；
3. 继续执行步骤1，重复M次，获取M个局部最小值对应的参数。
4. 最后以Deep Ensembles方法对每个预测进行平均。

实现此循环学习率的一种便捷方法是使用余弦退火学习率 。Snapshot Ensembles方法可以与Deep Ensembles方法结合，获取$M\times M$个参数集合。

### Stochastic weight averaging (SWA) 

SWA是在权重空间的集成，也就是模型权重(weight)/参数的平均。可以理解为对Snapshot Ensembles方法获得的权重进行平均后再预测。

**>>>>**[**论文**](https://arxiv.org/pdf/1803.05407)**&lt;&lt;&lt;&lt;**

![](/assets/ICDobDXVCoV7YKxIZ7NcW2JrnNc.png)

```Python
import torch
import torch.nn as nn
def apply_swa(model: nn.Module, 
              checkpoint_list: list,
              weight_list: list,
              strict: bool = True):
    """
    :param model:
    :param checkpoint_list: 要进行swa的模型路径列表
    :param weight_list: 每个模型对应的权重
    :param strict: 输入模型权重与checkpoint是否需要完全匹配
    :return:
    """
    checkpoint_tensor_list = [torch.load(f, map_location='cpu') for f in checkpoint_list]
    for name, param in model.named_parameters():
        try:
            param.data = sum([ckpt['model'][name] * w for ckpt, w in zip(checkpoint_tensor_list, weight_list)])
        except KeyError:
            if strict:
                raise KeyError(f"Can't match '{name}' from checkpoint")
            else:
                print(f"Can't match '{name}' from checkpoint")
    return model
```

- **SWA-Gaussian (SWAG)**

在SWAG中，高斯分布拟合到SEns的快照。

1. 先用SEns获取参数集合$\{\theta_i\}_{i=1}^M$。
2. Gaussian分布的均值$=\frac{1}{M}\sum^M\theta_i$。
3. Gaussian分布的方差：$\Sigma=\frac{1}{\text{Q}-1}\sum_{j=1}^{Q}(\theta_{j}-\bar{\theta}_{j})(\theta_{j}-\bar{\theta}_{j})^{T}$

   1. 拟合对角协方差矩阵;保持参数和参数平方的移动平均值（每次迭代更新一次），并在训练结束时计算协方差矩阵。
   2. 将协方差估计为对角协方差和低秩矩阵之和：

Q 定义了矩阵的秩，可以看作是该方法的超参数。Q通常设置为M。

### Randomized priors

随机先验(Randomized priors)通常使用两个NN的加权和来近似一个函数，即$u(x)\approx u_\theta(x) + \beta u_\Theta(x)$，所有其他方法通常用单个 NN 近似。这两个 NN 通常共享相同的超参数，包括 NN 架构、激活函数、初始化方法和先验分布，并且$\beta$是一个固定常数，以平衡它们对输出的贡献。在每次训练中，$\theta$和$\Theta$都是随机初始化的，只有前者被更新以优化损失函数，而后者在整个训练过程中保持不变。$u(x)$称为先验函数。为了执行BMA并获得不确定性，参数集变为$\{\hat \theta_j,\hat \Theta_j\}^M_{j=1}$，用于独立训练NN M次。因此，随机先验并不近似于后验分布$p(θ|D)$的NN参数，**不确定性来自于随机更新初始化的参数和随机生成的先验函数。**

### Random Forest

## Stacking/组合集成学习方法

![](/assets/Qd9Fb7zahoqcVOxgyU2c9TyLn6e.png)
