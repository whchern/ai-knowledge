---
title: "机器人基础"
order: 2
updated: 2026-10-31
---

## 六层结构

### 第一层：感知层（Perception）

**职责**：让机器人"看到"世界

常见传感器：

- **RGB 相机**：获取彩色图像，用于目标检测
- **深度相机（RGBD）**：如 Intel RealSense，同时获取颜色和距离
- **激光雷达（LiDAR）**：发射激光束，测量周围障碍物距离，输出点云
- **IMU（惯性测量单元）**：测量加速度和角速度，用于姿态估计

**输出**：原始数据 → 点云、图像、姿态角

> 类比：感知层就是机器人的"眼睛和耳朵"。没有感知层，机器人是盲的。

---

### 第二层：建模层（Modeling）

**职责**：让机器人"理解"自己和世界的空间关系

包含三个核心概念：

**① 机器人模型（URDF）**

<strong>URDF（Unified Robot Description Format）</strong>是用 XML 描述机器人结构的文件。它定义了：

- 有哪些连杆（link）
- 连杆之间用什么关节（joint）连接
- 每个部分的形状、质量、惯量

```XML
<!-- 一个简单的关节定义示例 -->
<joint name="joint1" type="revolute">
  <parent link="base_link"/>
  <child link="link1"/>
  <axis xyz="0 0 1"/>
  <limit lower="-3.14" upper="3.14" effort="100" velocity="1.0"/>
</joint>
```

**② 坐标系系统（TF / tf2）**

机器人身上每个关节、每个传感器都有自己的坐标系。tf2 负责管理这些坐标系之间的变换关系。

例如：相机看到杯子在"相机坐标系"下的位置是 (0.3, 0, 0.5)，但机械臂需要知道杯子在"机械臂基座坐标系"下的位置，这个转换就由 tf2 完成。

**③ 环境地图**

移动机器人需要地图来导航，机械臂需要知道工作空间中的障碍物位置。

**输出**：统一的空间表达，所有模块都能"说同一种语言"

---

### 第三层：规划层（Planning）

**职责**：决定机器人"怎么动"

- **路径规划（Path Planning）**：找到从 A 到 B 的无碰撞路径
- **运动规划（Motion Planning）**：在路径上加入速度、加速度约束，生成平滑轨迹
- **任务规划（Task Planning）**：更高层的决策，如"先拿杯子，再放到盒子里"

**输出**：轨迹（一系列带时间戳的位姿点）

---

### 第四层：控制层（Control）

**职责**：把轨迹转换成电机能执行的指令

核心工作：

- **逆运动学（IK）**：已知末端目标位置，求各关节角度
- **轨迹跟踪**：实时计算当前误差，调整控制量
- **PID 控制**：最常用的反馈控制算法

**输出**：关节角度指令、力矩指令

---

### 第五层：执行层（Hardware）

**职责**：真正让机器人动起来

- 电机驱动器接收控制指令
- 编码器反馈当前关节角度
- 末端执行器（夹爪、吸盘）执行抓取动作

---

### 第六层：系统层（System / Middleware）

**职责**：让以上所有层能协同工作

这就是 **ROS2** 的核心价值所在：

- 各模块之间的通信（Topic / Service / Action）
- 统一的时间戳和坐标系管理
- 参数配置、日志记录
- 可视化工具（RViz2）

## 常见传感器

### 机器人视觉感知

**优点：**

1. **丰富的信息获取**：相比其他传感器，视觉传感器可以提供更加丰富和详细的环境信息，包括形状、纹理、颜色等。
2. <strong>灵活性和适应性：</strong>视觉感知具有较高的灵活性和适应性，适用于不同形态和特征的环境。
3. **多模态信息融合**：视觉感知与其他传感器(如激光等)相互融合，可以提供更全面、准确的环境感知，弥补单一传感器的局限性，提高机器人感知的鲁棒性和可靠性。

**应用：**

1. 环境建模与地图构建
2. 目标检测与识别
3. 自主导航与路径规划

### 相机模型

查看>>[Spatial Vision](/cv/Spatial Vision)

### 色彩空间

![](/assets/embodied-ai/机器人基础/_index/01.png)

### IMU

### 激光雷达测距


![](/assets/embodied-ai/机器人基础/_index/02.png)


![](/assets/embodied-ai/机器人基础/_index/03.png)


### 状态/姿态估计

![](/assets/embodied-ai/机器人基础/_index/04.png)

#### 滤波器

## 机器人运动学

![](/assets/embodied-ai/机器人基础/_index/05.png)


![](/assets/embodied-ai/机器人基础/_index/06.png)


![](/assets/embodied-ai/机器人基础/_index/07.png)


![](/assets/embodied-ai/机器人基础/_index/08.png)


![](/assets/embodied-ai/机器人基础/_index/09.png)


麦克拉姆轮运动学模型：


![](/assets/embodied-ai/机器人基础/_index/10.png)


![](/assets/embodied-ai/机器人基础/_index/11.png)


## 运动控制系统

## 智能控制


---

## Reference

1. [机器人基础——坐标系与位姿变换](https://zhuanlan.zhihu.com/p/8965281237)
2. [为什么Roll、Pitch、Yaw的定义如此混乱？本文来讲透欧拉角的本质](https://zhuanlan.zhihu.com/p/1940774727674238008)
3. [Dive into Embodied AI](https://datawhalechina.github.io/dive-into-embodied-ai/docs/foundations/robotics-and-ros2/course_introduction#122-%E6%AD%A3%E8%BF%90%E5%8A%A8%E5%AD%A6forward-kinematicsfk)
