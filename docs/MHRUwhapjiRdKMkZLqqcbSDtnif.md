---
title: "运动学 & 坐标变换"
lastUpdated: "2026-10-31"
---

## 运动学

### 机械臂本质

机械臂本质上是一串"关节 + 连杆"的串联系统：

![](assets/SMIPbIWguoL1OYxSpNjcTZzdnDb.png)

每个关节有一个自由度（通常是旋转），关节角度的组合决定了末端的位置和姿态。

一个 6 自由度机械臂（如 UR5）有 6 个关节，可以让末端到达工作空间内任意位置和姿态。

#### 机械臂坐标系树

一个两连杆机械臂有这样的坐标系结构：

```Plain Text
world（世界坐标系）
  └── base（机械臂基座坐标系）
        └── link1（第一根连杆坐标系）
              └── link2（第二根连杆坐标系）
                    └── end_effector（末端执行器坐标系）
```

相邻两个坐标系之间的关系，可以用两个量描述：

- **平移**：子坐标系的原点，相对父坐标系原点偏移了多少
- **旋转**：子坐标系的轴方向，相对父坐标系旋转了多少角度

### 正运动学（Forward Kinematics, FK）


![](assets/IPNpb9zs7o7rKfxKVcYcquyanVd.png)


**关节角度定义:**
- **θ1**：第一根连杆相对 **基座坐标系**（通常取 x 轴正方向）的转角，可理解为「第一节在世界系里的朝向」。
- **θ2**：第二根连杆相对 **第一根连杆的指向** 的转角，不是相对世界 x 轴。因此第二根连杆在世界系里的绝对朝向是 **θ1 + θ2**，公式里第二项才会出现 `cos(θ1 + θ2)`、`sin(θ1 + θ2)`。
- 转角正方向一般取 **逆针向为正**（与图中常见画法一致）；若你的实物或 URDF 定义相反，只需在实现里统一符号即可。


### 逆运动学（Inverse Kinematics, IK)

同一个末端位置，可能有两种关节角度组合


![](assets/MfBYb4tAeoL2UgxvWgMcfi29nbf.png)


**只有一种解的情况：**
情况一：目标在工作空间边界（r = L1 + L2）
  两根连杆完全伸直，θ2 = 0°，只有一个解
情况二：目标太近（r = |L1 - L2|）
  两根连杆完全折叠，θ2 = ±180°，只有一个解
情况三：目标超出工作空间（r > L1 + L2 或 r &lt; |L1 - L2|）
  cos(θ2) 超出 [-1, 1] 范围，无解


## 旋转与变换


$$\begin{bmatrix}  x \\  y  \end{bmatrix}  =  \begin{bmatrix}  \cos\beta & \sin\beta \\  -\sin\beta & \cos\beta  \end{bmatrix}  \begin{bmatrix}  x' \\  y'  \end{bmatrix}$$


$$\begin{aligned}\begin{bmatrix}x' \\y'\end{bmatrix}=\begin{bmatrix}\cos\beta & -\sin\beta \\\sin\beta & \cos\beta\end{bmatrix}\begin{bmatrix}x \\y\end{bmatrix}+ \begin{bmatrix}t_1 \\t_2\end{bmatrix}\end{aligned}$$


$$\begin{aligned}\begin{bmatrix}x' \\y'\end{bmatrix}=\begin{bmatrix}\cos\beta & -\sin\beta \\\sin\beta & \cos\beta\end{bmatrix}^m\begin{bmatrix}x \\y\end{bmatrix}=\begin{bmatrix}\cos m\beta & -\sin m\beta \\\sin m\beta & \cos m\beta\end{bmatrix}\begin{bmatrix}x \\y\end{bmatrix}\end{aligned}\begin{aligned}\begin{bmatrix}x' \\y' \\1\end{bmatrix}=\begin{bmatrix}\cos\beta & -\sin\beta & t_1\\\sin\beta & \cos\beta & t_2 \\0 & 0 & 1 \end{bmatrix}\begin{bmatrix}x \\y \\1\end{bmatrix}\end{aligned}$$

1. **2维刚性变化**逆变换：m次旋转：

   1. **旋转**

   
   

$$\begin{aligned}  x' &= r \cos(\theta + \beta) = r \cos\theta \cos\beta - r \sin\theta \sin\beta \\   &= x \cos\beta - y \sin\beta \\  y' &= r \sin(\theta + \beta) = r \sin\theta \cos\beta + r \cos\theta \sin\beta \\   &= x \sin\beta + y \cos\beta  \end{aligned}$$

   

$$\begin{aligned}\begin{bmatrix}x' \\y'\end{bmatrix}=\begin{bmatrix}\cos\beta & -\sin\beta \\\sin\beta & \cos\beta\end{bmatrix}\begin{bmatrix}x \\y\end{bmatrix}\end{aligned}$$

   
   
   
   ![](assets/LAoLbCnJXo7hxmxY4xlckhUgnIe.png)
   
   

   1. **平移**
2. **Pitch, roll, yaw （相机模型）**


$$\begin{aligned}R &= R_z(\alpha) R_x(\beta) R_z(\theta) \\&= \begin{bmatrix}\cos\alpha & \sin\alpha & 0 \\-\sin\alpha & \cos\alpha & 0 \\0 & 0 & 1\end{bmatrix}\begin{bmatrix}1 & 0 & 0 \\0 & \cos\beta & \sin\beta \\0 & -\sin\beta & \cos\beta\end{bmatrix}\begin{bmatrix}\cos\theta & \sin\theta & 0 \\-\sin\theta & \cos\theta & 0 \\0 & 0 & 1\end{bmatrix}\end{aligned}$$


- 俯仰 Pitch $\theta$ 沿着X轴
- 偏航 Yaw: $\alpha$ 沿着Y轴
- 滚转 Roll: $\beta$ 沿着Z轴


![](assets/RE1Rb8OR0ojz4Exkm47cFtbjn2b.png)


![](assets/GMvcbeKa5oMyhNxRu5VcVbkFnL7.png)


1. **自由度 Degree of Freedom**

<strong>运动自由度：</strong>确定描述运动空间所需的最小变量个数

平面平移$R^2$: 2自由度

平面旋转 SO(2): 1 自由度

平面平移&旋转 SE(2): 3 自由度

空间平移 R3: 3 自由度

空间旋转 SO(3): 3 自由度

空间平移&旋转 SE(3): 6 自由度

<strong>机构自由度:</strong>确定描述位形空间所需的最小变量个数

位形(Coniguration)：机构的基本描述，确定机构所有点的位置

位形空间(C-space)：包含所有可能的机构位形的高维空间

**切比雪夫定律**


$$\begin{aligned}\text{dof} &= \underbrace{m(N - 1)}_{\text{刚体自由度数}} - \underbrace{\sum_{i=1}^J c_i}_{\text{关节数}} \quad \text{关节约束} \\&= m(N - 1) - \sum_{i=1}^J (m - f_i) \\&= m(N - 1 - J) + \sum_{i=1}^J f_i\end{aligned}$$


- $m$：刚体自由度数
- $N$：构件数量（包括基座）
- $J$：关节数量
- $f_i$：关节$i$对应的自由度数


---

## Ref

1. [Dive into Embodied AI](https://datawhalechina.github.io/dive-into-embodied-ai/docs/foundations/robotics-and-ros2/course_introduction#122-%E6%AD%A3%E8%BF%90%E5%8A%A8%E5%AD%A6forward-kinematicsfk)
