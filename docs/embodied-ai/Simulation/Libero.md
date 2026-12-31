---
title: "Libero"
order: 0
updated: 2025-10-21
---

LIBERO是具身智能VLA领域常用的评测基准，其基于RoboSuite，而RoboSuite又基于Mujoco引擎。

## 接口应用

1. 环境初始化

```Python
from libero.libero.envs import OffScreenRenderEnv

task_bddl_file = "...bddl_file_path"
env_args = {"bddl_file_name": task_bddl_file, 
             "camera_heights": resolution, 
             "camera_widths": resolution}
env = OffScreenRenderEnv(**env_args)
```


## 动作执行


1. controller = "OSC_POSE"

   - OSC_POSE：夹爪按顺序和线性地在x、y、z方向移动，然后按顺序相对于全局坐标系绕x轴、y轴、z轴旋转。
   - control_delta（Libero 为增量模式）
   
     - True：指令为相对于当前状态的增量
     - False：指令为绝对目标值
2. gripper_types = "default" 

   - 1（合），-1（开）


![](/assets/embodied-ai/Simulation/Libero/01.png)


## 输出结构

```Python
obs, reward, done, info = env.step(action)
# obs: 观测
"""
robot0_joint_pos_cos (7,) 
robot0_joint_pos_sin (7,)
robot0_joint_vel (7,)                 关节角速度
robot0_eef_pos (3,)                   末端执行器（End Effector）的位置
robot0_eef_quat (4,)                  末端执行器的姿态（四元数表示）
robot0_eef_quat_site (4,)             末端执行器上某特定“site”点的四元数姿态（可能是传感器点）
robot0_gripper_qpos (2,)              机械爪（夹爪）的相对位置（如开合距离）
robot0_gripper_aavel (2,)             机械爪的相对速度（即开合速度）
cube_pos (3,)
cube_quat (4,)
gripper_to_cube_pos (3,)
robot0_proprio-state (36,)            将所有robot0组件的参数合为一体

ronot1_
...
robot1_proprio-state

object-state (10,)                    任务特定的物体观测，如在TwoArmLift环境中提供锅的姿态

{camera_name}_image                   指定相机名称的图像观测，形状为(H, W, 3)
    - agentview_image
    - robot0_eye_in_hand_image
{camera_name}_depth                   指定相机名称的深度图像观测，形状为(H, W)
image-state（可选）                    堆叠的图像观测，默认禁用
"""
# reward： 奖励
# done：是否结束
# info
```
