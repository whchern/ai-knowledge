---
title: "torch.einsum()"
order: 2
updated: 2026-02-23
---

## einsum is all you needed！


和其它pytorch中的函数一样，torch.einsum是支持求导和反向传播的，并且计算效率非常高。einsum 提供了一套既简洁又优雅的规则，可实现包括但不限于：内积，外积，矩阵乘法，转置和张量收缩（tensor contraction）等张量操作，熟练掌握 einsum 可以很方便的实现复杂的张量操作，而且不容易出错。

求和会导致维度收缩，因此求和符号操作的指标总是只出现在公式的一边：


$$C_{ij}=\sum_{k}A_{ik}B_{kj}$$


$k$这个下标被求和了，求和导致了这个维度的消失，所以它只出现在右边而不出现在左边。这种只出现在张量公式的一边的下标被称之为**哑标**，反之为**自由标**。

1. **爱因斯坦求和约定：**

只出现在公式一边的指标叫做哑指标，针对哑指标的求和符号可以省略。


$$C_{ij}=A_{ik}B_{kj}$$


该公式表示：$C$这个张量的第$i$行第$j$列由$A$这个张量的第$i$行第$k$列和$B$这个张量的第$k$行第$i$列相乘，这样得到的是一个三维张量$\mathcal{D}$,其元素为$D_{ikj}$ ,然后对$D$在维度$k$上求和得到$C_{ij}$。公式展现形式中除了省去了求和符号，还省去了乘法符号(代数通识)。

```Python
C = torch.einsum("ik,kj->ij",A,B)
```

1. <strong>两个基本概念：</strong>自由索引/自由标（Free indices）和求和索引/哑标（Summation indices）：

- 自由索引，出现在箭头右边的索引。
- 求和索引，只出现在箭头左边的索引，表示中间计算结果需要这个维度上求和之后才能得到输出。

1. **基本规则**：

- 规则一，equation 箭头左边，在不同输入之间重复出现的索引表示，把输入张量沿着该维度做乘法操作，比如还是以上面矩阵乘法为例， "ik,kj->ij"，k 在输入中重复出现，所以就是把 a 和 b 沿着 k 这个维度作相乘操作；
- 规则二，只出现在 equation 箭头左边的索引，表示中间计算结果需要在这个维度上求和，也就是上面提到的求和索引；
- 规则三，equation 箭头右边的索引顺序可以是任意的，比如上面的 "ik,kj->ij" 如果写成 "ik,kj->ji"，那么就是返回输出结果的转置，用户只需要定义好索引的顺序，转置操作会在 einsum 内部完成。

1. **两条特殊规则：**

- equation 可以不写包括箭头在内的右边部分，那么在这种情况下，输出张量的维度会根据默认规则推导：**把输入中只出现一次的索引取出来，然后按字母表顺序排列**，比如上面的矩阵乘法 "ik,kj->ij" 也可以简化为 "ik,kj"，根据默认规则，输出就是 "ij" 与原来一样；
- equation 中支持 "..." 省略号，用于表示用户并不关心的索引。

## einsum基础范例

### 张量转置

```Python
#张量转置
A = torch.randn(3,4,5)
#B = torch.permute(A,[0,2,1])
B = torch.einsum("ijk->ikj",A) 

print("before:",A.shape)
print("after:",B.shape)

before: torch.Size([3, 4, 5])
after: torch.Size([3, 5, 4])

# 张量转置
A = torch.randn(2, 3, 4, 5)
torch.einsum('...ij->...ji', A).shape
# torch.Size([2, 3, 5, 4])

# 等价操作
A.permute(0,1,3,2)
A.transpose(2,3)
```

### 取对角元

```Python
#取对角元
A = torch.randn(5,5)
#B = torch.diagonal(A)
B = torch.einsum("ii->i",A)
print("before:",A.shape)
print("after:",B.shape)

before: torch.Size([5, 5])
after: torch.Size([5])
```

### **迹trace**

```Python
# 计算矩阵的迹
torch.einsum('ii', torch.randn(4, 4))
```

### 求和降维

```Python
#求和降维
A = torch.randn(4,5)
#B = torch.sum(A,1)
B = torch.einsum("ij->i",A)
print("before:",A.shape)
print("after:",B.shape)

before: torch.Size([4, 5])
after: torch.Size([4])

#求和
a = torch.arange(6).reshape(2, 3)
torch.einsum('ij->', [a])
tensor(15.)

```

### 哈达玛积

```Python
#哈达玛积
A = torch.randn(5,5)
B = torch.randn(5,5)
#C=A*B
C = torch.einsum("ij,ij->ij",A,B)
print("before:",A.shape, B.shape)
print("after:",C.shape)

before: torch.Size([5, 5]) torch.Size([5, 5])
after: torch.Size([5, 5])
```

### 向量内积

```Python
#向量内积
A = torch.randn(10)
B = torch.randn(10)
#C=torch.dot(A,B)
C = torch.einsum("i,i->",A,B)
print("before:",A.shape, B.shape)
print("after:",C.shape)

before: torch.Size([10]) torch.Size([10])
after: torch.Size([])
```

### 向量外积


$$a\times b=\begin{vmatrix}\mathrm{i}&\mathrm{j}&\mathrm{k}\\x_1&y_1&z_1\\x_2&y_2&z_2\end{vmatrix}=(y_1z_2-y_2z_1)i-(x_1z_2-x_2z_1)j+(x_1y_2-x_2y_1)k$$


```Python
#向量外积
A = torch.randn(10)
B = torch.randn(5)
#C = torch.outer(A,B)
C = torch.einsum("i,j->ij",A,B)
print("before:",A.shape, B.shape)
print("after:",C.shape)

before: torch.Size([10]) torch.Size([5])
after: torch.Size([10, 5])
```

### 矩阵乘法

```Python
#矩阵乘法
A = torch.randn(5,4)
B = torch.randn(4,6)
#C = torch.matmul(A,B)
C = torch.einsum("ik,kj->ij",A,B)
print("before:",A.shape, B.shape)
print("after:",C.shape)

before: torch.Size([5, 4]) torch.Size([4, 6])
after: torch.Size([5, 6])
```

### 张量缩并

```Python
#张量缩并
A = torch.randn(3,4,5)
B = torch.randn(4,3,6)
#C = torch.tensordot(A,B,dims=[(0,1),(1,0)])
C = torch.einsum("ijk,jih->kh",A,B)
print("before:",A.shape, B.shape)
print("after:",C.shape)

before: torch.Size([3, 4, 5]) torch.Size([4, 3, 6])
after: torch.Size([5, 6])
```

## einsum实操

### bilinear注意力机制

例如：双线性变换。这是向量内积的一种扩展，一种常用的注意力机制实现方式。

不考虑batch维度时，双线性变换的公式如下：


$$A=qWk^T$$


考虑batch维度时，无法用矩阵乘法表示，可以用元素计算公式表达如下：


$$A_{ij}=\sum_{k}\sum_{l}Q_{ik}W_{jkl}K_{il}=Q_{ik}W_{jkl}K_{il}$$


```Python
#例：bilinear注意力机制

#====不考虑batch维度====
q = torch.randn(10) #query_features
k = torch.randn(10) #key_features
W = torch.randn(5,10,10) #out_features,query_features,key_features
b = torch.randn(5) #out_features

#a = q@W@k.t()+b  
a = torch.bilinear(q,k,W,b)
print("a.shape:",a.shape)


#=====考虑batch维度====
Q = torch.randn(8,10)    #batch_size,query_features
K = torch.randn(8,10)    #batch_size,key_features
W = torch.randn(5,10,10) #out_features,query_features,key_features
b = torch.randn(5)       #out_features

#A = torch.bilinear(Q,K,W,b)
A = torch.einsum('bq,oqk,bk->bo',Q,W,K) + b
print("A.shape:",A.shape)


a.shape: torch.Size([5])
A.shape: torch.Size([8, 5])
```

### scaled-dot-product注意力机制

用einsum来实现更常见的scaled-dot-product形式的 Attention。

不考虑batch维度时，scaled-dot-product形式的Attention用矩阵乘法公式表示如下：


$$a=\text{softmax}\left(\frac{qk^T}{d_k}\right)$$


考虑batch维度时，无法用矩阵乘法表示，可以用元素计算公式表达如下：


$$A_{ij}=\text{softmax}\left(\frac{Q_{in}K_{ijn}}{d_k}\right)$$


```Python
#例：scaled-dot-product注意力机制

#====不考虑batch维度====
q = torch.randn(10)  #query_features
k = torch.randn(6,10) #key_size, key_features

d_k = k.shape[-1]
a = torch.softmax(q@k.t()/d_k,-1) 

print("a.shape=",a.shape )

#====考虑batch维度====
Q = torch.randn(8,10)  #batch_size,query_features
K = torch.randn(8,6,10) #batch_size,key_size,key_features

d_k = K.shape[-1]
A = torch.softmax(torch.einsum("in,ijn->ij",Q,K)/d_k,-1) 

print("A.shape=",A.shape )


a.shape= torch.Size([6])
A.shape= torch.Size([8, 6])
```


### **multi-head attention**


$$QK^\top orS_{ijbh}=\sum_dQ_{ibhd}K_{jbhd}$$


$$\underset{{\mathrm{seq}}}{\operatorname*{\operatorname*{\operatorname*{softmax}}}}\left(\frac{QK^{\top}}{\sqrt{d_{k}}}\right)V$$


```Python
# q k v均为 [seq_len, batch_size, heads, d_k] 
attn = torch.sottmax(torch.einsum('ibhd,jbhd->ijbh', query, key)/torch.sqrt(d_k),-1) 
# 理解为ibhd,jbhd->ibhj->ijbh

# attn [seq_len, seq_len, batch_size, heads]
# value [seq_len, batch_size, heads, d_k] 

x = torch.einsum("ijbh,jbhd->ibhd", attn, value)
# x [seq_len, batch_size, heads, d_k]

```

---

[ref][**einsum函数说明**](https://www.cnblogs.com/qftie/p/16245124.html)
