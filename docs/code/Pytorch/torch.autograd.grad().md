---
title: "torch.autograd.grad()"
order: 1
updated: 2025-08-14
---

## torch.autograd.grad()[[1](https://zhuanlan.zhihu.com/p/530879775)][[2](https://blog.csdn.net/THUChina/article/details/112597379)]

| **torch.autograd.grad**(**outputs** = (y1,y2,...,yn),  **inputs** = (x1,x2,...,xm),  **grad_outputs**=(v1,v2,...vn),       **retain_graph**=None, **create_graph**=False, **only_inputs**=True,  **allow_unused**=False, **is_grads_batched**=False) |
|-|
| outputs = (y1,y2,...,yn), 函数  <br/>inputs = (x1,x2,...,xm)，自变量  <br/>grad_outputs=(v1,v2,...vn)，“向量雅可比积（vector-Jacobian product）” 中的   “向量”标量output：grad_outputs=None      <br/>retain_graph=None,  False/True 是否保存计算梯度的计算图所占内存  <br/>create_graph=False,  False/True 是否构造此导数的计算图，从而允许计算更高阶导数  <br/>only_inputs=True,   <br/>allow_unused=False,  False/True 是否允许存在未出现在计算图中的变量计算梯度  <br/>is_grads_batched=False,  False/True 是否将每个张量的第一维将被解释为批次维 |

- eg:

1. 输入：$\vec{y}_j,\vec{x}_i,\vec{v}_j$；$i=1,...,m$；$j=1,...,n$；$\vec{y}_j$，$\vec{v}_j$形状一致
2. 令$y=\sum_{j=1}^n{\vec{v}_j}\cdot \vec{y}_j$， “$\cdot$“为向量内积运算
3. 对任意$i\in \{1,2,...,m\}$，
4. 记$\vec{x}_i=\left( x_{i_1},x_{i_2},...,x_{i_s} \right)$，
5. 则$\vec{g}_i=\left( \frac{\partial y}{\partial \vec{x}_{i_1}},\cdots ,\frac{\partial y}{\partial \vec{x}_{i_s}} \right)$ ；
6. 输出元组$\mathbf{g}=\left( \vec{g}_1,\vec{g}_2,...,\vec{g}_m \right)$。

```Python
(g1,g2) = torch.autograd.grad(
    outputs = (y1,y2,y3),       #shape = (1,n)
    inputs = (x1,x2),           #shape = (1,m)
    grad_outputs=(v1,v2,v3),   #shape = (1,n)
    retain_graph=None, 
    create_graph=False, 
    only_inputs=True, 
    allow_unused=False, 
    is_grads_batched=False
)
""" 该函数行为：
y = v1 @ y1 + v2 @ y2 + v3 @ y3 【@ 代表内积，此时 y 是一个标量了】
g1 = 雅可比矩阵(y,x1) 【形状为 1 x m1】
g2 = 雅可比矩阵(y,x2) 【形状为 1 x m2】
返回 (g1,g2)
"""
```

程序会将$v_j$(通常是单位向量)与$y_j$两两做内积然后相加，得到合并的标量输出$y$，然后对每一个$x_i$的每一个分量$x_{ik}(k=1,2,...,s)$，计算$y$对$x_{ik}$的偏导数，最后把$x_{ik}$组装成$g_i$；最后$m$个$x_i$对应$m$个$g_i$合并成一个元组后返回。

- 函数执行一遍后若再次对求偏导会报错，因为执行一遍后会删除计算图，除非设置**retain_graph=True。**
- 若之后想求$g_i$对$x_i$的偏导（也就是高阶导）会报错，因为$g_i$没有连接$x_j$的计算图，除非设置 **create_graph=True（此时 retain_graph=create_graph=True）。**
- only_inputs参数没有效果，已被弃用。
- is_grads_batched默认为 False，若设置为 True 会完全改变程序行为，详解如下：

输入：$\vec{y}_j$，$\vec{x}_i$，$\mathbf{V}_j$；$i=1,...,m$；$j=1,...,n$；$\vec{y}_j$与$\mathbf{V}_j$第一维的每个元素形状一致：


$$\mathbf{V}_i=\left( \begin{matrix}v_{i_{11}}& \cdots& v_{i_{1p}}\\ \vdots& \ddots& \vdots\\ v_{i_{N1}}& \cdots& v_{i_{Np}}\\\end{matrix} \right)$$

记$\vec{y}_i=\left( y_{i_1},y_{i_2},...,y_{i_p} \right)$，

令$\vec{y}=\sum_{j=1}^n{\mathbf{V}_j}\cdot \vec{y}_{j}^{T}$，“$\cdot$” 为矩阵乘法运算，对任意$i\in \{1,2,...,m\}$，


$$\vec{g}_i=\nabla_{\vec{x}_i}\vec{y}=\left( \begin{matrix}        \frac{\partial y_1}{\partial \vec{x}_{i_1}}&                \cdots&                \frac{\partial y_1}{\partial \vec{x}_{i_s}}\\        \vdots&                \ddots&                \vdots\\        \frac{\partial y_N}{\partial \vec{x}_{i_1}}&                \cdots&                \frac{\partial y_N}{\partial \vec{x}_{i_s}}\\\end{matrix} \right)$$

记$\vec{x}_i=\left( x_{i_1},x_{i_2},...,x_{i_s} \right)$，则

输出元组$\mathbf{g}=\left( \vec{g}_1,\vec{g}_2,...,\vec{g}_m \right)$。

```Python
 def derivation_f(f, x):
    # 计算雅克比矩阵的转置
    Jac_t = torch.stack([torch.autograd.grad(
        outputs=f[:, i], 
        inputs=x, 
        grad_outputs=torch.ones_like(f[:, i]), 
        create_graph=True,
        retain_graph=True
    )[0] for i in range(f.shape[1])])
    return Jac_t.T
```
