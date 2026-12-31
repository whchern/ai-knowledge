---
title: "Spatial Vision"
order: 5
updated: 2025-08-17
---

## Camera 

### Insrtinsic/Extrinsic(相机内参/外参)

reference:https://blog.csdn.net/weixin_44278406/article/details/112986651

![](/assets/OGXabG64goLwHbxKR7YcL4E6nwb.png)

![](/assets/GktmbHmPboezaPx6awsc9yqbnmd.png)

- 图像像素坐标系：表示三维空间物体在图像平面上的投影，像素是离散化的，其坐标原点在CCD图像平面的左上角，$u$轴平行于CCD平面水平向右，$v$轴垂直于$u$轴向下，坐标使用$(u,v)$来表示。图像宽度$W$，高度$H$。
- 图像物理坐标系：坐标原点在CCD图像平面的中心$x$,$y$轴分别平行于图像像素坐标系的$(u,v)$轴，坐标用$(x,y)$表示。
- 相机坐标系：以相机的光心为坐标系原点，$X_c$、$Y_c$轴平行于图像坐标系的$x$,$y$轴，相机的光轴为$Z_c$轴，坐标系满足右手法则。**相机的光心可理解为相机透镜的几何中心。**
- 世界坐标系：用于表示空间物体的绝对坐标，使用$(X_w, Y_w, Z_w)$

![](/assets/A9AcbOLjeoeayAxbGdTcqSb7nTe.png)

1. 刚体变换：旋转$R$，平移$T$，$T$为三维平移向量

世界坐标系->相机坐标系

![](/assets/Wk6LbSLSBoRmGpxTXbLcW6Kinrj.png)

![](/assets/OWrPbPh7lotMlpx2EOBcrRXnnhg.png)

1. 透视投影：焦距f相机坐标系->图像坐标系

   ![](/assets/Dqb7bFk7zoYMEuxXBIXczynxn1f.png)
2. 仿射变换：图像坐标离散化，dX, dY:像素宽高

![](/assets/DJamb96x4ortLpxy8y6cjv87nSb.png)

综合以上，可得：

![](/assets/AUG3bHiyAoMCpYxCcofcidUanZc.png)

![](/assets/K5L8b6q8bo7vAdxiUJxcrbDYnTe.png)

- **Skewness and Distortion**

  - Skewness(偏态)指的是相机Sensor的两个轴不垂直，即xy之间有一个小夹角。Skewness的解决方法是把这个夹角找到，并在Intrinsic中反映出来。
  - Distortion包含：
  
    1. *Radial Distortion* (径向畸变)：由于透镜形状的制造工艺导致。且越向透镜边缘移动径向畸变越严重。径向畸变的两种类型：Pincushion(枕形畸变) 及 Barrel(桶形畸变)。
  
    ![](/assets/BpHJbjZtfo013lxyYKucIFIHngh.png)
  
    1. *Tangential distortion* (切向畸变)：本质上是相平面和相机坐标系存在一个夹角，即“图像Sensor和镜头截面不平行”。
  
    ![](/assets/XNPRbfArqoY3Uux30srcsWbXnZc.png)
- 相机内参中的焦距fx，fy

当图像是正方形时($f_x=f_y$)，针孔模型推导：


$$\frac{f}{d}=\frac{x}{w}=\frac{y}{h}$$


对于矩形图像：


$$\frac{f_x}{d}=\frac{x}{w}$$


$$\frac{f_y}{d}=\frac{y}{h}$$


因为像素元不是正方形，x，y方向的图片像素尺寸不值一：

![](/assets/XHGYbwhkUoHm1PxSbYucH0FMnUg.png)

- 深度图与3D点云转换

两者的转换只涉及相机的内参矩阵(**世界坐标原点和相机原点是重合的**)：

- fx，fy 分别为镜头 x，y 方向的焦距（成像平面到镜头的距离）
- cx，cy 分别是光心（镜头中心点在成像平面的投影）在图像坐标系（原点位于图像左上角，水平为 x，垂直为 y）下的坐标。

![](/assets/M4REbCEyformOTxKAEAcoslonob.png)


$$X=\frac{(u-c_x)Z}{f_x}$$


$$Y=\frac{(v-c_y)Z}{f_y}$$


### 视场角(FOV)

![](/assets/DXmab3OdgoNZzWxhn2Scy6pynyc.png)

## Camera Calibration

狭义上说，标定就是去**校正这部分误差**，让传感器尽量准确一点。其次，当涉及到**两个或者多个**传感器的标定的时候<strong>，往往还包括计算出这些传感器间的相互位置关系。</strong>因此常说的标定包括两部分内容<strong>：传感器误差的校正、传感器相互之间的位置关系。</strong>

### Monocular d<strong>epth Estimation(</strong>单目深度估计)

survey blog:https://blog.csdn.net/m0_58969377/article/details/138087764

https://www.cnblogs.com/autodriver/p/18092575

#### **Method**

1. 绝对深度测量（Absolute Depth Estimation）：绝对深度测量的目标是估计场景中每个像素点到观察者（通常是相机）的实际物理距离。它提供了一个具有实际尺度的深度图，可以用于精确测量物体的大小和场景的布局。**绝对深度测量通常需要额外的传感器或设备，如立体相机、结构光扫描仪或激光雷达（LiDAR）**，这些设备能够提供额外的深度信息。在没有额外传感器的情况下，实现绝对深度测量是非常具有挑战性的，因为它需要解决尺度模糊性（Scale Ambiguity）问题。
2. 相对深度估计（Relative Depth Estimation）：相对深度估计的目标是确定场景中物体之间的相对位置关系，而不是它们的绝对距离。它通常用于场景中物体的排序和分层，而不是精确测量物体的大小或距离。**相对深度估计可以通过单目图像、运动信息或使用深度学习模型来实现，这些模型可以从图像内容中学习深度线索**。相对深度估计在许多应用中已经足够，如自动驾驶车辆的障碍物检测和避障，以及增强现实（AR）中的虚拟物体放置。

两种估计可以相互补充。例如，在自动驾驶系统中，**相对深度估计可以用来快速识别和分类障碍物，而绝对深度测量则可以用来精确计算与障碍物的距离**，以做出更精确的避障决策。相对深度估计往往更容易实现，因为它不需要额外的传感器，并且可以利用现有的图像数据。然而，当需要精确的三维重建或测量时，绝对深度测量可能是必要的。

#### 深度学习基于单目视觉的深度估计

survey:https://zhuanlan.zhihu.com/p/111759578

- 传统编解码结构  
深度估计任务是从二维图像到二维深度图像的预测，因此整个过程是一个自编码过程，包含编码和解码，通俗点就是下采样和上采样。这类结构主要有FCN框架和U-net框架，二者的下采样过程都是利用了卷积和池化，而上采样利用了逆卷积/转置卷积(Deconvolution)和upsample。
- 深度回归网络  
早期的单目深度估计网络框架基本上都是直接利用了上面所提到的两个基础框架进行了预测，为了让这类框架更好的应用于深度估计问题，一般都从以下几个方面着手：更好的backbone模型、多尺度、更深的网络。《Deeper Depth Prediction with Fully Convolutional Residual Networks》
- 深度分类网络将深度估计问题变为回归问题的缺点在于，太依赖于数据集的场景，并且由于图像中深度往往是分层的，类似于等高线之类的，所以也有学者将深度估计变为一个分类问题，而类别数就是将最远实际距离划分为多份而制作的。《Deep Ordinal Regression Network for Monocular Depth Estimation》

马尔可夫链：https://zhuanlan.zhihu.com/p/38343732

单目：https://blog.csdn.net/qunniem/article/details/116268511

#### Metric 3D

Summary: 将图片和ground truth焦距输入到模型，模型将焦距和图片映射到共享焦距空间，在共享焦距空间计算Depth后再将Depth变换回原来的焦距空间，得出真实Depth

v1:https://arxiv.org/pdf/2307.10984

v2:https://arxiv.org/pdf/2404.15506

1. Focal & depth

![](/assets/W6zUbFGtOoeyOaxrsAjcBtstnpf.png)

![](/assets/JtYsb6gXuoiQDXxQOBLc8GpqnPc.png)

$S$表示空间位置，$S'$表示像素位置。

- **transforming depth labels**相同成像(同一张图片)，不同相机情况下：若不同的两个相机焦距分别为$f$，$f^c$，对应图像深度为$D^*$，$D^*_c$，$\omega_d=\frac{f^c}{f}$。$S' = S\frac{f}{D^*}$$S' = S\frac{f^c}{D^*_c}$则$D^*_c=\omega_dD^*$，$D^*=\frac{1}{\omega_d}D^*_c$，用同一个模型预测不同的焦距拍摄照片的深度存在困惑。
- **transforming input images**

另一个角度来看，奇异性是由相似的图像外观造成的（此时深度不一样）。因此，也可以对输入图像进行缩放，以模拟规范相机的成像效果。图像$I$以比例$\omega_r = \frac{f^c}{f}$进行缩放，即$I_c=\tau(I,\omega_r)$，其中$\tau$表示调整图像大小，此时图片对应相机模型为$\{f^c,\omega_ru_0,\omega_rv0\}$  ，焦距和光心都被缩放。**注意图片对应的深度图也要进行同等比例缩放，但不需要改变深度值，即$D_c^*=\tau(D^*,\omega_r)$。在推理时，如果对输入图像进行了缩放，那么也要对预测的深度图进行还原，即$D^*=\tau(D_c^*,1/\omega_r)$。**

```Python
#输入数据变换
for ori_f  in ori_focal:
    # to canonical space
    scalor = canonical_focal_length / ori_f
    img_size = (data_i_cfg.original_size[0]*scalor,  data_i_cfg.original_size[1]*scalor)
    log_str += 'To canonical space: focal length, %f -> %f; size, %s -> %s\n' %(ori_f, canonical_focal_length, data_i_cfg.original_size, img_size)
    
    # random resize in augmentaiton
    resize_range = data_i_cfg.data.train.pipeline[1].ratio_range
    resize_low = (img_size[0]*resize_range[0],  img_size[1]*resize_range[0])
    resize_up = (img_size[0]*resize_range[1],  img_size[1]*resize_range[1])
    log_str += 'Random resize bound: %s ~ %s; \n' %(resize_low, resize_up)
```

1. v1 通过深度标签转换以及输入图像转换技术，将不同焦距相机拍摄的图像以及深度信息转换到共享的规范相机空间，再在相机空间里进行深度估计，训练模型在共享规范相机空间的深度估计能力，以降低模型在训练时候面对不同焦距，深度下拍出相似照片时候产生困惑，降低模型处理的数据难度，提高模型的预测能力。在预测的时候，图片会被变换到共享规范空间预测深度，再将深度信息逆转换会原始空间。

![](/assets/EYkubS9dyoZw07xVbmwcPSufn4l.png)

1. v2 在v1的基础上，进一步提升，利用表面法线信息不存在尺度多义性的特点，将表面法线信息不经过变换后（法线信息有放缩不变性）与变换后预测的深度信息ConvGRU模型的进行融合，多步迭代后预测深度信息与表面法线信息于Ground True进行约束。训练预测模型。(takes focal length as input and is trained end-to-end to predict metric depth and surface normals. )

![](/assets/Ux5rbHlXnoDA4jx2wwfcYw8vnpd.png)

![](/assets/HOZybddezoOKg9xeOFRccF8Kn3e.png)

### Disparity Estimation，视差估计/双目深度估计

**无监督学习的方法。**

不使用真实的深度图作为监督信号。

整体思路：假设有一个双目相机，将真实的左视图作为网络的输入，经过一个卷积神经网络之后的输出是两张分别对应双目左视图和右视图的视差图。此时，将真实的右视图拿出来，预测得到的基于左视图为基底的视差图与这个真实的右视图一起进行处理，就可以得到重建后的左视图。相似的，也可以得到重建后的右视图。拿重建后的左右视图和真实的左右视图做对比，可以得到loss函数，从而通过反向传播训练网络。相当于变向的拿真实的左右图来代替真实的深度图作为groudtruth，避开了深度图作为label的问题。这就将深度预测的问题看成了回归问题。

示意图：

![](/assets/LPcVb5UtWo96tNxjMDXcUZGFnxU.png)

训练的时候是通过双目图像，但做前向预测的时候，是输入单张图，网络就可以预测视差$d$，由相机基线$b$和焦距$f$，可以算出深度$Depth = \frac{bf}{d}$。得到的深度信息具有绝对尺度。

《Unsupervised Monocular Depth Estimation with Left-Right Consistency》&lt;-不适用于纹理不清晰的场景，容易将大片颜色类似的图像块视为一个整体。

《Single View Stereo Matching》

#### 视差到深度推导

refer=: https://blog.csdn.net/qq_40918859/article/details/123984329

1. 几何法

假设双目系统是标准形式，即：

- 两相机内参数相同，即焦距、分辨率等参数一致；
- 两相机光轴平行；
- 成像平面处于同一水平线；

$O_{L}$、$O_{R}$分别为左右相机光心，$b$为两相机基线长度，$P$为空间中的一点，$P_{L}$、$P_{R}$分别为$P$在左右相机成像平面上的像点，$f$为相机的焦距。以左相机为主坐标系，两相机只有存在X轴方向上平移变换。

![](/assets/PwHrbUknbo4DFSxKy1dcxfFRny5.png)

由 $\triangle O_L AP \sim \triangle O_L CP_L$ 和$\triangle O_R BP \sim \triangle O_R DP_R$可得：


$$\frac{Z}{f} = \frac{PA}{x_L - x_C} = \frac{PB}{x_D - x_R} = \frac{PA + PB}{x_L - x_R + (x_D - x_C)} = \frac{b}{d + (x_D - x_C)}$$


$d=x_L-x_R$为对应点的视差值，进而得到：


$$Z = \frac{bf}{d + (x_D - x_C)}$$


由于两相机参数相等，因此$x_D - x_C = 0$，故而有：

$Z = \frac{bf}{d}$。（通常$b$，$d$是像素单位，因此$f$也要上像素单位）

### State Estimation，位姿估计

1. **Pitch, roll, yaw**

![](/assets/Ts1NbhOxPo3CKBx3fkvcqVmznUh.png)

## Simultaneous Localization and Mapping, SLAM

## Structure from motion, SFM


## 3D sensing

### LiDAR

##  Multiview 3D reconstructions
