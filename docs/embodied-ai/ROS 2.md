---
title: "ROS 2"
order: 1
updated: 2025-08-16
---

## 四大通讯机制

1. 话题(Topic):基于发布-订阅模式的通信方式允许节点之间异步交换数据。
2. 服务(Serice)同步通信方请求，客户端发送并返服务端处理回结果。
3. 参数(Parameter)用于机器人参数的设置和读取。
4. 动作(Action)支持复杂行为的通信方式，服务端可以反馈处理进度，客户端可以取消请求。

## Ros 2应用框架

1. Gazebo，一个强大的开源仿真工具，可用于模拟机器人行为和环境。
2. Navigation 2框架，为移动机器人提供导航功能，
3. Moveit 2框架，用于机械臂的运动规划。

## Install 

教程>> https://blog.csdn.net/weixin_55944949/article/details/140373710

简易安装（小鱼教程）：

```Bash
# 查看系统版本
lsb_release -a

wget http://fishros.com/install -O fishros && . fishros
# ubuntu 22.04 所以对应ROS2版本为 humble

# 乌龟机器人测试
# 新建终端运行，启动机器人
ros2 run turtlesim turtlesim_node
# turtlesim 是功能包名字
# turtlesim_node 是可执行文件名字

# 新建终端运行，启动控制面板（控制时候可能延迟）
ros2 run turtlesim turtle_teleop_key

# 新建终端查看后台节点控制图
rqt

```

## ROS 2使用指南

1. 创建功能包

```Python
ros2 pkg create --bulid-type ament_pyhton --license Apache-2.0 package_name
# bulid-type 指定构建类型
# license 指定开源协议类型
```

1. 构建包入口，包构建会生成install和log两个文件


![](/assets/BlJZbO2U7omjIIxPmyZcJKkTn3f.png)


![](/assets/GllCbwgE2o6WjvxPyOlcoVXGnTc.png)


1. 构建包

```Python
colcon bulid #修改文件时候需要重新build

# install文件下setup.bash可以配置包运行需要路径
source setup.bash

# 构建后运行
ros2 run your_package_name processfile
```

### 节点

ROS2的节点是用于进行话题订阅和发布的可执行程序，同时可用使用服务，配置参数和执行行动等。

#### Python 示例

ROS 2 提供了python客户端库rclpy

```Python
import rclpy
from rclpy.node import Node

def main():
    rclpy.init()
    node = Node("python_node")
    node.get_logger().info("Hello world!") # 获取日志记录器，并用info方法输出日志
    rclpy.spin(node) # 启动节点，会循环监控话题数据
    rclpy.shutdown() # 关闭节点，释放资源
    
if __name__=="__main__":
    main()

# 设置日志输出格式
export RCUTILS_CONSOLE_OUTPUT FORMAT=[{function_name : line_number}]: message}}
```

### 话题通讯

ROS 2的话题机制有四个关键点：发布者（Publishers），订阅者（Subscribers），话题（topic）名称，话题类型

以海龟模拟器为例：

```Bash
# 启动模拟器
ros2 run turtlesim turtlesim_node
# 查看节点信息
ros2 node info /turtlesim
# 输出：
# ---
# Subscribers:
#     /parameter_events: rcl_interfaces/msg/ParameterEvent
#     /turtle1/cmd_vel: geometry/msg/Twist
# Publisher:
#     /parameter_events: rcl_interfaces/msg/ParameterEvent
#     /rosout: rcl_interfaces/msg/Log
#     /turtle1/color_sensor: turtlesim/msg/Color
#     /turtle1/pose: turtlesim/msg/Pose
# ...
# Publishers 部分下是该节点发布的所有话题

# 输出话题数据
ros2 topic echo /turtle1/pose
# ---
# 输出：
# x:5.544444561004639
# y:5.544444561004639
# theta:0.0
# linear_velocity:0.0
# angular_velocity:0.0
# ...

# 输出话题信息
ros2 topic info /turtle1/cmd_vel -v
# 输出：
# ---
# Type: geometry_msgs/msg/Twist
# Publisher count: 0
# Subscription count: 1
# ...

# 查看消息结构的定义
ros2 interface show geometry_msgs/msg/Twist

# 话题发布-线速度
ros2 topic pub /turtle1/cmd_vel gepmetry_msgs/msg/Twist "{linear: {x: 1.0}, angular: {z:-1.0}}"
# -r 用于调整频率Hz
```

#### Python 话题通讯

```Python
import rclpy
```
