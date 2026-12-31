---
title: "Agent"
order: 11
updated: 2026-03-06
---

在人工智能领域，智能体被定义为任何能够通过传感器（Sensors）感知其所处环境（Environment），并自主地通过执行器（Actuators）采取行动（Action）以达成特定目标的实体。


大模型Agents的技术，本质上就是写prompt，让模型仿照你的方式来进行执行的一种应用范式，prompt里面包含一些tools的描述，然后我们可以根据模型的输出使用一些外部tools(例如计算器，搜索API，数据库，程序接口，各种模型的API)，能使用外部的API，知识库，那大模型就厉害了，只要写好prompt，几乎能干玩游戏，机器人控制，RPA等事情。

目前有两种类型的Agents：

- **Action agents**: 在每个时间步长，使用所有先前操作的输出来决定下一个操作；
- **Plan-and-execute agents**：预先决定完整的行动顺序，然后在不更新计划的情况下全部执行。

Action Agents适合小型的任务，而plan-and-execute agents更适合需要保持长期目标的复杂任务，通常最好的方法是通过让plan-and-execute agent使用action agents来执行计划，将action agents的动态性与plan-and-execute agent的计划能力相结合。


---

- [Hello-Agents《从零开始构建智能体》](https://datawhalechina.github.io/hello-agents/#/)
