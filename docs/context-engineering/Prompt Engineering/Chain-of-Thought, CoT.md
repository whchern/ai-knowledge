---
title: "Chain-of-Thought, CoT"
order: 0
updated: 2026-03-02
---

## [Chain-of-Thought, CoT](https://export.arxiv.org/pdf/2201.11903v6.pdf)

CoT是一个三元组&lt;输入，思维链，输出>输入，在Prompt的样例中，给出CoT的形式输入，LLM在回答时会模仿CoT的形式给出中间推理的步骤，并且给出最终结果。

![](/assets/context-engineering/Prompt Engineering/Chain-of-Thought, CoT/01.png)

完整的包含 CoT 的 Prompt 往往由**指令（Instruction）**，<strong>逻辑依据（Rationale），示例（Exemplars）</strong>三部分组成。一般而言指令用于描述问题并且告知大模型的输出格式，逻辑依据即指 CoT 的中间推理过程，可以包含问题的解决方案、中间推理步骤以及与问题相关的任何外部知识，而示例则指以少样本的方式为大模型提供输入输出对的基本格式，每一个示例都包含：问题，推理过程与答案。

以是否包含示例为区分，可以将 CoT 分为 Zero-Shot-CoT 与 Few-Shot-CoT，**Zero-Shot-CoT 不添加示例而仅仅在指令中添加一行经典的“Let's think step by step”，就可以“唤醒”大模型的推理能力。而 Few-Shot-Cot 则在示例中详细描述了“解题步骤”，让模型照猫画虎得到推理能力。**

1. 模型规模小会导致 CoT 失效；
2. 简单的任务 CoT 不会对模型性能带来提升；
3. 训练数据内部彼此相互联结程度的增加可以提升 CoT 的性能；
4. **示例中的错误，或者无效的推理步骤不会导致 CoT 性能的下降**；

## [Chain-of-Thought-Self-Consistency, Self-Consistency CoT](https://export.arxiv.org/pdf/2203.11171v4.pdf)

Self-consistency是对CoT方法的改进，相比于CoT只进行一次采样回答，SC采用了多次采样的思想，最终选择consistent的回答作为最终答案。SC的成立的基础是文章认为，一个复杂的推理问题可以采用多种不同的方式进行解决，最终都可以得到正确答案。人类思考同一个问题可能会有不同的思路，但是最后可能得到相同的结论。可以理解为“一题多解”“条条大路通罗马”。SC相比于CoT性能进一步得到了更大的提升。

![](/assets/context-engineering/Prompt Engineering/Chain-of-Thought, CoT/02.png)

通过多次采样回答，最终选择一致性最高的结果作为最终结果，这在很大程度上可以避免LLM随机性带来的错误问题。

```Python
import random

# 假设的语言模型生成中间步骤
def generate_chain_of_thought(query):
    steps = [
        "分析问题",
        "将问题分解为子问题",
        "解决每个子问题",
        "组合解决方案"
    ]
    random.shuffle(steps)
    answer = "最终答案"
    return steps, answer

# 生成多条思维链
def generate_multiple_chains(query, num_chains=5):
    chains = []
    for _ in range(num_chains):
        chains.append(generate_chain_of_thought(query))
    return chains

# 选择最一致的答案
def select_consistent_answer(chains):
    answers = [chain[1] for chain in chains]
    return max(set(answers), key=answers.count)

# 示例使用
query = "如何解决问题 X？"
chains = generate_multiple_chains(query)
consistent_answer = select_consistent_answer(chains)

print("生成的思维链：")
for i, chain in enumerate(chains):
    print(f"链 {i + 1}：步骤: {chain[0]}, 答案: {chain[1]}")
print(f"一致答案：{consistent_answer}")
```

## [Tree-of-Thoughts, ToT](https://export.arxiv.org/pdf/2305.10601v1.pdf)

![](/assets/context-engineering/Prompt Engineering/Chain-of-Thought, CoT/03.png)

ToT将问题建模成对一棵树进行搜索的过程，树的每个节点代表着部分解决方案和当前的思路。一个ToT需要解决四个问题：

1. 如何将中间过程分解为思考步骤？
2. 在不同状态下如何生成潜在的思路？
3. 如何启发式的对当前状态进行评估？
4. 该用什么样的搜索算法？


1. 问题分解（Thought decomposition）

ToT的第一步首先在于将复杂问题拆解成为小问题。由于ToT方法要求模型在每一节点产生多种方案，因此对于问题拆解的要求较高，拆解后的问题不宜过大也不宜过小。

1. 想法生成器（Thought generator）

给定一个树节点 ，有两种生成k个方案的方法：

- CoT prompt根据每个状态s生成 ，这种方式适用于方案空间丰富的场景（如写作）。
- 使用propose prompt，，这种方式适用于方案有限的场景（如实验中的24点）。

1. 状态评价器（State evaluator）

利用LM对现有状态进行评估。与想法生成器相似，作者提出两种评估方式：

- 对每个状态，让LM给出数值或分级的评价（好/中/差）
- 让LM在不同的状态间进行投票式选择，投票多次后选择得票率最高的选项。

1. 搜索算法

针对树形结构，进行广度优先（Breadth-first search, BFS）与深度优先（Depth-first search, DFS）两种搜索算法

## Prompt Chaining(链式提示)

链式提示的核心思想在于不是一次性给出一个复杂的指令或问题给模型，而是将大问题分解成一系列更小、更具体的子问题，每个子问题通过生成的文本作为下一个提示的基础，逐步引导模型向目标输出逼近。

使用链式提示有以下4点好处：　　

1. 提高性能：通过将任务分解为多个子任务，链式提示能够有效提高大型语言模型（LLM）的响应质量，减少错误，并使得生成的内容更加符合用户的预期。
2. 增加透明度：链式提示有助于提高LLM应用的透明度，使得开发者和用户更容易理解模型的工作流程和决策过程。
3. 增强控制性：链式提示为文本生成提供了更大的控制权，允许用户精确地指定所需的输出，特别是在输入数据有噪声或模棱两可的情况下。
4. 提高可靠性：链式提示通过为模型提供更好的语境和更有针对性的输入来帮助降低错误率，从而提高模型的可靠性

```Python
# 案例1：故事创作
# Prompt 1: “生成一个故事的主角，他是一个勇敢的骑士。”
# Prompt 2: “基于这个骑士，创造一个他必须战胜恶龙的故事情节。”
# Prompt 3: “将这个骑士和恶龙的故事发展成一个完整的短篇故事。”
# 案例2：旅行规划
# Prompt 1: “根据用户的兴趣点，列出巴黎的三个必游景点。”
# Prompt 2: “为每个景点提供详细的游览建议和背景信息。”
# Prompt 3: “结合用户的时间和预算，制定一个完整的巴黎旅行日程。”

import openai

def get_response(prompt):
    response = openai.chat.completions.create(
        model="gpt-4o",
        messages=[{"role": "user", "content": prompt}]
    )
    return response.choices[0].message.content

# 第一步：提取关键词
text = "人工智能正在改变医疗行业，通过分析医学影像提高诊断准确率。"
step1_prompt = f"请从以下文本中提取核心关键词：{text}"
keywords = get_response(step1_prompt)

# 第二步：基于关键词生成推文
step2_prompt = f"请根据这些关键词写一条吸引人的微博推文：{keywords}"
final_tweet = get_response(step2_prompt)

print(f"最终输出: {final_tweet}")

# ====================================================================

from langchain.prompts import PromptTemplate
from langchain.chains import LLMChain, SequentialChain
from langchain_openai import ChatOpenAI

llm = ChatOpenAI(model="gpt-4o")

# 第一个链：总结
summary_prompt = PromptTemplate.from_template("请总结这段话的内容: {input_text}")
summary_chain = LLMChain(llm=llm, prompt=summary_prompt, output_key="summary")

# 第二个链：翻译
translate_prompt = PromptTemplate.from_template("请将以下内容翻译成英文: {summary}")
translate_chain = LLMChain(llm=llm, prompt=translate_prompt, output_key="english_summary")

# 组合成顺序链
overall_chain = SequentialChain(
    chains=[summary_chain, translate_chain],
    input_variables=["input_text"],
    output_variables=["summary", "english_summary"]
)

result = overall_chain({"input_text": "你的长文本内容..."})

# ==================================================================

import os
from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

# 推荐用 .env 文件加载环境变量
# from dotenv import load_dotenv
# load_dotenv()
# 确保 OPENAI_API_KEY 已在 .env 文件中设置

# 初始化语言模型（推荐使用 ChatOpenAI）
llm = ChatOpenAI(temperature=0)

# --- 提示 1：信息提取 ---
prompt_extract = ChatPromptTemplate.from_template(
  "请从以下文本中提取技术规格：\n\n{text_input}"
)

# --- 提示 2：转为 JSON ---
prompt_transform = ChatPromptTemplate.from_template(
  "请将以下技术规格转为 JSON 格式，包含 'cpu'、'memory' 和 'storage' 三个键：\n\n{specifications}"
)

# --- 用 LCEL 构建链 ---
# StrOutputParser() 将 LLM 消息输出转为字符串
extraction_chain = prompt_extract | llm | StrOutputParser()

# 全链将提取链的输出作为 'specifications' 变量传递给转换提示
full_chain = (
  {"specifications": extraction_chain}
  | prompt_transform
  | llm
  | StrOutputParser()
)

# --- 运行链 ---
input_text = "新款笔记本配备 3.5GHz 八核处理器、16GB 内存和 1TB NVMe SSD。"

# 用输入文本字典执行链
final_result = full_chain.invoke({"text_input": input_text})

print("\n--- 最终 JSON 输出 ---")
print(final_result)
```

## [Chain-of-Verification, CoVe](https://arxiv.org/pdf/2309.11495)

CoVe 的核心思想是让大模型像人类一样，通过“审校”过程检查和修正自己的输出。不同的是，这一过程完全由模型自主完成，无需外部干预。它的**工作流程**可以总结为以下四个步骤：

1. 生成初始回答：模型首先根据用户的问题生成一个初步回答。例如，用户提问“希拉里·克林顿的出生地是哪里？”，模型可能会回答：“希拉里·克林顿出生在纽约。”
2. 计划验证问题：模型分析自己的回答，找出需要验证的关键事实，并生成具体的问题。例如，从“希拉里·克林顿出生在纽约”中提取出验证问题：“希拉里·克林顿哪一年在纽约出生？”
3. 执行验证：模型独立回答这些验证问题。关键在于，这一阶段不让模型看到原始回答，以避免重复之前的错误。研究表明，模型在回答具体、独立的事实问题时，准确性会显著提高。
4. 生成最终验证回答：根据验证结果，模型修正初始回答中的错误或不一致之处，输出最终答案。

![](/assets/context-engineering/Prompt Engineering/Chain-of-Thought, CoT/04.png)

```Python
def cove_pipeline(query, llm):
    # 步骤1：生成初始回答
    baseline_response = generate_baseline(query, llm)
    
    # 步骤2：规划验证问题
    verification_questions = plan_verifications(query, baseline_response, llm)
    
    # 步骤3：执行验证（隔离原始回答）
    verification_results = []
    for question in verification_questions:
        answer = execute_verification(question, llm)  # 不包含原始回答
        verification_results.append((question, answer))
    
    # 步骤4：生成最终验证回答
    final_response = generate_final_response(query, baseline_response, 
                                            verification_results, llm)
    
    return final_response
    
# 提示词
# 初始回答阶段
"""
请回答以下问题：{query}
"""

# 规划验证阶段
"""
原问题：{query} 初始回答：{baseline_response} 请为上述回答中的关键事实生成需要验证的问题列表。每个问题应针对一个具体事实。
"""

# 执行验证阶段（不包含原始回答）
"""
请回答以下问题：{verification_question}
"""

# 最终回答阶段
"""
原问题：{query}
初始回答：{baseline_response}
验证问题及回答：{verification_results}
请根据验证结果提供修正后的最终回答。
"""
```

- 例子

![](/assets/context-engineering/Prompt Engineering/Chain-of-Thought, CoT/05.png)

## Graph-of-Thoughts, GoT

## Algorithm-of-Thoughts, AoT

## Skeleton-of-Thought, SoT

## Program-of-Thoughts, PoT
