---
title: "SFT"
order: 0
updated: 2026-04-19
---

## SFT4LLM

### SFT数据量

**[ref]**[SFT数据量怎么选](https://www.douyin.com/video/7620459487022845247)

1. SFT实践BLOG

   - OpenAI：[OpenAI Developers](https://developers.openai.com/api/docs/guides/supervised-fine-tuning) | [Fine-tuning best practices](https://developers.openai.com/api/docs/guides/fine-tuning-best-practices)
   - Anthropic： [Best practices and lessons for fine-tuning Anthropic’s Claude 3 Haiku on Amazon Bedrock](https://aws.amazon.com/cn/blogs/machine-learning/best-practices-and-lessons-for-fine-tuning-anthropics-claude-3-haiku-on-amazon-bedrock/)，实际是aws对C3haiku的微调实践
   - Google：[Supervised Fine Tuning for Gemini: A best practices guide](https://cloud.google.com/blog/products/ai-machine-learning/master-gemini-sft)
   - HuggingFace smol course：[smol course](https://huggingface.co/learn/smol-course/en/unit1/3)
2. 数据量**质量胜于数量：1,000 个精心策划的示例通常优于 10,000 个平庸的示例。**

   1. API微调，垂域格式控制/分类/抽取等窄任务方向微调验证，用最小数据量验证可行性，各家推荐：
   
      - OpenAI：50条逐步增加
      - Anthropic：50-100条迭代优化
      - Google：100条起步扩展到数千条

   - HuggingFace smol course：1000条最少，推荐10000+（通用能力微调验证）
3. 数据格式：

   - 数据格式要求一致，最好是结构化数据，结构一致
   - 数据标注一致性，数据标注准则要求一致，模型性能上限受标注一致性水平影响
   - 用系统提示词定义角色/任务，xml结构化提示词，嵌入推理链，不止给出答案
4. 数据分布：

   - 训练数据与真实场景分布要一致，分布偏差会导致低的推理精度
   - 数据集的多样性，数据集的每一个子集都要有明确的目标，多样化的类别与子集数据内分布一致
   - 训练推理系统提示词/指令一致，用训练时候最好的提示词/指令用于推理，尤其再训练数据&lt;100条时候，一致的提示词可以帮助模型建立稳定的行为框架，降低模型对范式的学习难度，若没有模型则不得不通过完全示范来学习。
5. 学习率与Batch size

   - 小数据优先调整Batch size
   - 大数据优先调学习率
6. 其他

   - 先在小模型上测试验证可行性，在增大数据量和参数量
   - 使用消融实验验证数据的贡献，确认数据的有效性，进行数据筛选
   - 不同来源数据容易重复尤其是多个数据集用同一个教师模型生成数据时候，要数据去重，去除冗余数据，避免低效训练
   - 数据难度与模型参数量挂钩，不同的模型要使用不同难度的数据集，对于小模型，通常难度较高的推理数据无法提升模型的能力
   - SFT更擅长改变输出格式和风格，遵循特定的工作流程，学会何时，如何回复，主要应用于行为模式的调整，其知识在pretrian阶段已经大致确定

## SFT4VLM

## SFT4VLA
