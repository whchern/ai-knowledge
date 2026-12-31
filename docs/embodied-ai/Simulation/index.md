---
title: "Simulation"
order: 10
updated: 2025-10-12
---

## 仿真基础概念

1. GPU屏幕渲染意为当前屏幕渲染，指的是GPU的渲染操作是在当前用于显示的屏幕缓冲区中进行。意为离屏渲染，指的是GPU在当前屏幕缓冲区以外新开辟一个缓冲区进行渲染操作。

   - <strong>GPU渲染机制：</strong>CPU 计算好显示内容提交到 GPU，GPU 渲染完成后将渲染结果放入帧缓冲区，随后视频控制器会按照 VSync 信号逐行读取帧缓冲区的数据，经过可能的数模转换传递给显示器显示。
   - On-Screen Rendering

   - Off-Screen Rendering

## Robosutie

![](/assets/embodied-ai/Simulation/_index/01.png)

1. controller

   1. OSC_POSE：夹爪按顺序和线性地在x、y、z方向移动，然后按顺序相对于全局坐标系绕x轴、y轴、z轴旋转。
   2. OSC_POSITION：夹爪按顺序和线性地在x、y、z方向相对于全局坐标系移动。
   3. IK_POSE：夹爪按顺序和线性地在x、y、z方向移动，然后按顺序相对于本地机器人末端执行器坐标系绕x轴、y轴、z轴旋转。
   4. JOINT_POSITION：机器人关节按顺序以可控的方式移动。
   5. JOINT_VELOCITY：机器人关节按顺序以可控的方式移动。
   6. JOINT_TORQUE：与其他控制器不同，关节力矩控制器预计行为相对迟缓，因为该“控制器”实际上只是用于直接控制mujoco执行器的中的力矩控制器。因此，零力矩的“中性”值不能保证在机器人具有非零速度时保持稳定！

## Mujoco

## Isaacsim

## SAPIEN


---

## Reference

1. [robosuite强化学习-2.Environment相关](https://blog.csdn.net/2302_76774649/article/details/144573086)
2. [知乎：具身智能Robosuite](https://zhuanlan.zhihu.com/p/6621264369)
3. [Robosuite 不简明使用教程](https://zhuanlan.zhihu.com/p/641729250)
4. [LIBERO（Lifelong Robot Learning）库速览（含代码）](https://zhuanlan.zhihu.com/p/1925242848942495014)
5. [机器人持续学习基准LIBERO系列1——基本介绍与安装测试](https://blog.csdn.net/weixin_53610475/article/details/135350317?spm=1001.2014.3001.5501)
6. [MuJoCo中freejoint的qpos和qvel的说明](https://zhuanlan.zhihu.com/p/689855259)
7. [mujoco_py中的xpos和qpos分别是什么意思](https://zhuanlan.zhihu.com/p/667642714)
8. [聊一聊“Sim”（上）——一览机器人模拟器生态](https://zhuanlan.zhihu.com/p/679638777)
