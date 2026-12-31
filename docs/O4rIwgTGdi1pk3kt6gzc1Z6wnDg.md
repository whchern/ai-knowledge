---
title: "硬件知识"
lastUpdated: "2025-09-21"
---

## 计算机

![](assets/Xf8GbNRnJo3VkRxolNOclZdCnAf.png)

1. **内存**：

   1. CPU的内存通常为DDR4类型，每个模块提供20-25Gb/s的带宽。
2. **存储**：

   1. 硬盘驱动器（hard disk drive，HDD），大约100IOPS（Input/Output Operation Per Second，每秒输入/输出操作）的速度工作，带宽大约为100-200MB/s
   2. 固态驱动器（solid state drives，SSD）,IOPS可以达到10万到50万，带宽可以达到1-3GB/s。固态驱动器中的存储单元磨损得比较快（通常在**几千次**写入之后就已经老化了）。磨损程度保护算法能够将退化平摊到许多单元。也就是说，**不建议将固态驱动器用于交换分区文件或大型日志文件**。

## 训练模型算力的单位

### 计算机储存单位

| 1 bit | binary digit | 最小的数据单位（0 或 1） |
|-|-|-|
| 1 Byte | 字节 | 1 Byte = 8 bits |
| 1 KB | 千字节 | 1 KB = 1024 Bytes |
| 1 MB | 兆字节 | 1 MB = 1024 KB = 1,048,576 Bytes |
| 1 GB | 吉字节 | 1 GB = 1024 MB |
| 1 TB | 太字节 | 1TB = 1024GB  |

### OPS

OPS(Operations per Second)指的是每秒处理次数，但通常是默认对INT8整型数的处理次数（INT8省略不写），加上FL后FLOPS指的是对FP32浮点数的处理次数。针对算力速度方面的TOPS和FLOPS，这里的T指的是量级（Tera ，万亿，10^12），同理TFLOPS专门指每秒对浮点数处理的达到多少万亿次数。

- **OPS (operations per second)**  每秒处理次数
- **FLOPS (Floating point number operations per second)** 每秒处理浮点数次数
- **TOPS (Tera operations per second)** 每秒处理的万亿次数
- **TFLOPS (Tera Floating point number operations per second)** 每秒处理浮点数的万亿次数

### FLOPS

FLOPS（Floating Point Operations per Second）指每秒浮点(FP32)运算次数，为评估计算速度的单位。主要作为用来描述硬件性能的指标。

```Plain Text
1 MFLOPS（megaFLOPS）等于每秒一百万（=10^6）次的浮点运算。
1 GFLOPS = 10^3 MFLOPS（gigaFLOPS）等于每秒十亿（=10^9）次的浮点运算。
1 TFLOPS = 10^3 GFLOPS（teraFLOPS）等于每秒一万亿（=10^12）次的浮点运算。
1 PFLOPS = 10^3 TFLOPS（petaFLOPS）等于每秒一千万亿（=10^15）次的浮点运算。
1 EFLOPS = 10^3 PFLOPS（exaFLOPS）等于每秒一百京（=10^18）次的浮点运算。
1 ZFLOPS = 10^3 EFLOPS（zettaFLOPS）等于每秒十万京（=10^21）次的浮点运算。
```

### FLOPs

FLOPs（Floating Point Operations）指**浮点运算次数**，描述总计算量的单位。FLOPs可以用来衡量一个模型/算法的总体复杂度（即所需要计算量），在论文中比较流行的单位是GFLOPs：1 GFLOPs=10^9 FLOPs。

在工业界模型实际部署中，常常使用**QPS** (queries per second，即每秒处理的个数）作为指标来评估模型每秒能够处理的速度，即QPS可以用来描述一个模型或者服务在GPU尽可能打满的情况下每秒能处理查询的个数，通常作为线上服务或者机器的性能指标。

### MACs

MACs (Multiply ACcumulate operations)指乘加累积操作次数，有时也用MAdds（Multiply-Add operations）表示，是微处理器中的特殊运算。MACs也可以为是描述总计算量的单位，但常常被人们与FLOPs概念混淆(Python第三方包Torchstat、Thop等），实际上一个MACs包含一个乘法操作与一个加法操作，因此1个MACs约等价于2个FLOPs，即 1 MACs = 2 FLOPs ，1GMACs = 10^9 MACs。

## GPU精度

### 浮点数FP（Floating-Point）

- **FP16（半精度）**：16-bit，适合深度学习训练和推理，但需要混合精度技术避免数值不稳定。例如：NVIDIA GPU中使用Tensor Core加速FP16矩阵运算；

![](assets/BWNGbLsfPoKCGix2knoc2yk8n7e.png)

- **FP32（单精度）**：32-bit，通用计算标准，平衡精度和速度，适合传统科学计算和图形渲染；
- **FP64（双精度）**：64-bit，超高精度，用于金融建模、气候模拟等对误差敏感的场景（但消费级GPU通常阉割FP64性能）；
- **BF16/BFloat16**：16-bit，保留与FP32相同的指数范围，牺牲尾数精度，专为深度学习设计（如Google TPU、NVIDIA Ampere架构）；

![](assets/XVP8bCwsUozj1yxJPkccYT2ZnWg.png)

- **TF32（TensorFloat-32）**：19-bit，NVIDIA Ampere架构专用，自动加速FP32计算，无需修改代码；
- **FP8（8-bit）**：最新格式（如NVIDIA Hopper架构），专为大模型训练设计，显存占用极低。

### 不同精度对内存的占用

- fp32精度，一个参数需要32 bits, 4 bytes / 4B
- fp16精度，一个参数需要16 bits, 2 bytes / 2B  
- int8精度，一个参数需要8 bits, 1 byte / 1B
- 混合精度（fp16/32）训练，模型参数和激活值是以fp16的格式进行保存，前向和反向传播中也使用fp16的权重和激活值进行计算。然而为了在反向传播结束时有效地计算和参数更新，保证梯度更新的正确（混合精度训练fp16会有一个大的累积舍入误差，例如大的浮点数+小的浮点数，会体现不出来），通常会同时拷贝一份fp32的参数权重和优化器状态(包括动量估计+梯度方差)。

  > 即混合精度使用Adam优化算法，需要保存以下状态信息：
  > 
  > Fp16的参数、梯度（2 +2 内存消耗）
  > 
  > Fp32的参数、动量、方差（4 +4 +4 内存消耗）
  > 
  > 一个参数为4，则混合精度训练需要占用4倍的模型参数内存大小，全float32需要4倍的模型参数内存大小（不需要参数备份），若梯度使用Fp32混合精度会略高

## GPU 硬件特点

### **GPU内存层次结构**

**RAM**（Random Access Memory）：可随机访问的存储器，CPU 或其他处理器可以在任何位置快速读写。一般是**易**失性内存，断电后数据会丢失。


- SRAM（Static RAM，静态随机存取存储器）

  - 缓存 (Cache)、寄存器、高速缓冲
- DRAM（Dynamic RAM，动态随机存取存储器）

  - 主内存 (System RAM)、常规显存
- HBM（High Bandwidth Memory，高带宽内存）

  - GPU / AI 加速器中的高速显存、贴近处理器的高速数据通道


![](assets/Cl4Kbhmouo84kYx80TCc0XswnSh.png)


- **片上内存(on chip)**：主要用于缓存（cache）及少量特殊存储单元（例如texture），其特点是“存储空间小，但带宽大”。SRAM就属于片上内存
- **片下内存(off chip)**：主要用于全局存储（global memory），即常说的显存，其特点是“存储空间大，但带宽小”，HBM属于片下内存

**在硬件计算时，会先从显存（HBM）中把数据加载到片上（SRAM），在片上进行计算，然后将计算结果再写回显存中。**

### GPU计算流程


![](assets/JN0Lbn9EKorngZxjkuVcEAukn8e.png)


![](assets/EZMQbQAkSop0NnxWVhEcYkcNnAh.png)


- <strong>SM（Streaming Multiprocessors，流式多处理器）：</strong>负责GPU计算的一个核心组件，GPU的计算单元，一个SM又可以由若干个SMP（SM Partition）组成。SM就好比CPU中的一个核，但不同的是一个CPU核一般运行一个线程，但是一个SM却可以运行多个轻量级线程（由Warp Scheduler控制，一个Warp Scheduler会抓一束线程（32个）放入cuda core（图中绿色小块）中进行计算）。
- **HBM2**：即显存。
- **L1缓存/shared memory**：每个SM都有自己的L1缓存，用于存储SM内的数据，被SM内所有的cuda cores共享。SM间不能互相访问彼此的L1。NV Volta架构后，L1和shared memory合并（Volta架构前只有Kepler做过合并），目的是为了进一步降低延迟。合并过后，用户能写代码直接控制的依然是shared memory，同时可控制从L1中分配多少存储给shared memory。**Flash attention中SRAM指的就是L1 cache/shared memory。**
- **L2缓存**：所有SM共享L2缓存。L2缓存不直接由用户代码控制。L1/L2缓存的带宽都要比显存的带宽要大，也就是读写速度更快，但是它们的存储量更小。

GPU的计算流程：将数据从显存（HBM）加载至on-chip的SRAM中，然后由SM读取并进行计算。计算结果再通过SRAM返回给显存。

### 计算限制与内存限制

- **硬件算力$\pi$：**也称为计算平台的性能上限，指的是一个计算平台倾尽全力**每秒钟所能完成的浮点运算数**。单位是 `FLOPS` or `FLOP/s`。
- **硬件带宽**$\beta$：也即计算平台的带宽上限，指的是一个计算平台倾尽全力每秒所能完成的内存交换量。单位是`Byte/s`。
- **计算强度(Operational Intensity)上限**$\frac{\pi}{\beta}$：两个指标相除即可得到计算平台的计算强度上限。它描述的是在这个计算平台上，**单位内存交换最多用来进行多少次计算**。单位是`FLOP/Byte`。
- 模型的理论性能 ：即模型在计算平台上所能达到的每秒浮点运算次数（理论值）。单位是`FLOPS`or`FLOP/s`。

如下图所示，**Roof-line**描述了模型在一个计算平台的限制下，到底能达到多快的浮点计算速度，即算力决定“屋顶”的高度（绿色线段），带宽决定“房檐”的斜率（红色线段）。

![](assets/FSWBbUcHYoV2vZxQM3YcimPYnve.png)


$$P = \begin{cases} \beta \cdot I, & \text{when } I &lt; I_{\max} \quad \text{\textcolor{red}{Memory Bound}} \\ \pi, & \text{when } I \geq I_{\max} \quad \text{\textcolor{green}{Compute Bound}}\end{cases}$$


- **计算约束**——此时HBM访问所花费的时间相对较低，不管模型的计算强度$I$有多大，它的理论性能$P$最大只能等于计算平台的算力$\pi$。例如，具有较大内维数的矩阵乘法和具有大量通道的卷积。
- **带宽约束**——当模型的计算强度$I$小于计算平台的计算强度上限$I_{max}$时，由于此时模型位于“房檐”区间，因此模型理论性能$P$的大小完全由计算平台的带宽上限 $\beta$（房檐的斜率）以及模型自身的计算强度$I$所决定。例如，elementwise 操作 (如activation, dropout 等) 和规约操作 (如sum, softmax, batch normalization, layer normalization等)。

> - $\pi_t$: 某个算法的总运算量，单位FLOPs
> - $\beta_t$：某个算法所需要的总数据读取存储量，单位Byte
> - $T_{cal}$：某算法计算消耗时间，单位s，$T_{cal}=\frac{\pi_t}{\pi}$
> - $T_{load}$：某算法存储数据消耗时间，单位s，$T_{load}=\frac{\beta_t}{\beta}$
> - $T$：对某个算法，完整计算所耗费的总时间，单位s，满足$T=max(T_{cal}, T_{load})$
> 
> 一个算法运行的总时间，取决于计算时间和数据读取时间中的最大值。(计算与读取可以同时进行)
> 
> $T_{cal}>T_{load}$：计算限制，$\frac{\pi_t}{\pi}>\frac{\beta_t}{\beta}$, $\frac{\pi_t}{\beta_t}>\frac{\pi}{\beta}$
> 
> $T_{cal}<T_{load}$：内存限制，$\frac{\pi_t}{\pi}<\frac{\beta_t}{\beta}$, $\frac{\pi_t}{\beta_t}<\frac{\pi}{\beta}$

## 计算时间

![延迟数字](assets/SbqNbQPgOoJZMmxoZ96cVcJUnXf.png)

---

## Reference 

[Dive into Deep Learning](https://zh-v2.d2l.ai/chapter_computational-performance/hardware.html#cpu)
