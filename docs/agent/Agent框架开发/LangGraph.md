---
title: "LangGraph"
order: 3
updated: 2026-03-14
---

<strong>[tutorial]</strong>https://langgraph.com.cn/index.html

LangGraph 将智能体的执行流程建模为一种状态机（State Machine），并将其表示为有向图（Directed Graph）。在这种范式中，图的节点（Nodes）代表一个具体的计算步骤（如调用 LLM、执行工具），而边（Edges）则定义了从一个节点到另一个节点的跳转逻辑。

- LangGraph 基本构成要素：

1. 全局状态（State）：通常被定义为一个 Python 的 `TypedDict`

   ```Python
   from typing import TypedDict, List
   
   # 定义全局状态的数据结构
   class AgentState(TypedDict):
       messages: List[str]      # 对话历史
       current_task: str        # 当前任务
       final_answer: str        # 最终答案
       # ... 任何其他需要追踪的状态
   ```
2. 节点（Nodes）：每个节点都是一个接收当前状态作为输入、并返回一个更新后的状态作为输出的 Python 函数。

   ```Python
   # 定义一个“规划者”节点函数
   def planner_node(state: AgentState) -> AgentState:
       """根据当前任务制定计划，并更新状态。"""
       current_task = state["current_task"]
       # ... 调用LLM生成计划 ...
       plan = f"为任务 '{current_task}' 生成的计划..."
       
       # 将新消息追加到状态中
       state["messages"].append(plan)
       return state
   
   # 定义一个“执行者”节点函数
   def executor_node(state: AgentState) -> AgentState:
       """执行最新计划，并更新状态。"""
       latest_plan = state["messages"][-1]
       # ... 执行计划并获得结果 ...
       result = f"执行计划 '{latest_plan}' 的结果..."
       
       state["messages"].append(result)
       return state
   ```
3. 边（Edges）：负责连接节点，定义工作流的方向。

   ```Python
   def should_continue(state: AgentState) -> str:
       """条件函数：根据状态决定下一步路由。"""
       # 假设如果消息少于3条，则需要继续规划
       if len(state["messages"]) < 3:
           # 返回的字符串需要与添加条件边时定义的键匹配
           return "continue_to_planner"
       else:
           state["final_answer"] = state["messages"][-1]
           return "end_workflow"
   ```
