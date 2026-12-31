---
title: "Torch 维度变换"
order: 3
updated: 2025-08-14
---

## .reshape/.view区别

**两个都是做维度变换。**

- view的速度会更快，但是view无法处理内存不连续的张量。通常会与.contiguous()搭配使用。
- reshape可以处理内存非连续张量，reshape在执行前会判断张量的内存是否连续，若内存不连续，reshape则自动将张量内存连续。

## .permute/.transpose区别

**两个都是torch中的装置函数**

**相同点**

1. 都是返回转置后矩阵。
2. 都可以操作高维矩阵，`permute`在高维的功能性更强。

**合法性不同**

1. `torch.transpose(x)`合法， `x.transpose()`合法。
2. `tensor.permute(x)`不合法，`x.permute()`合法。


- `transpose()`

1. 只有`transpose()`有后缀格式：`transpose_()`：后缀函数的作用是简化如下代码：

```Python
x = x.transpose(0,1)
等价于
x.transpose_()
# 相当于x = x + 1 简化为 x+=1

torch.transpose(input, dim0, dim1, out=None) → Tensor
```

1. `transpose()`只能一次操作两个维度
2. `transpose()`中的`dim`没有数的大小区分，或者说没有位置区别，输出结果一定是交换dim0，dim1的位置


- `permute()`

```Python
permute(dims) → Tensor
```

1. `permute()`可以一次操作多维数据，且必须传入所有维度数，因为`permute()`的参数是`int*`。
2. `permute()`中的`dim`有数的大小区分，`dim`输入的位置对应转置的位置


## squeeze

## expand
