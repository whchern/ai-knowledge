---
title: "RAG"
order: 1
updated: 2024-09-29
---

## 检索增强生成技术（Retrieval-Augmented Generation，RAG）

**本质：借助于在大模型输入时携带相关的私有知识上下文，通过获取外部数据来响应查询来补充模型，从而确保更准确和最新的输出。**

![](/assets/context-engineering/RAG/_index/01.png)

### Naive RAG

![](/assets/context-engineering/RAG/_index/02.png)

**完整的RAG应用流程主要包含两个阶段：**

- 数据准备阶段：数据提取——>文本分割——>向量化（embedding）——>数据入库。
- 应用阶段：用户提问——>数据检索（召回）——>注入Prompt——>LLM生成答案。

**数据准备阶段：**

1. **数据提取：**

   1. 数据加载：包括多格式数据加载、不同数据源获取等，根据数据自身情况，将数据处理为同一个范式。
   2. 数据处理：包括数据过滤、压缩、格式化等。
   3. 元数据获取：提取数据中关键信息，例如文件名、Title、时间等 。
2. **文本分割：考虑两个因素：**（1）embedding模型的Tokens限制情况；（2）语义完整性对整体的检索效果的影响。

   1. 句分割：以”句”的粒度进行切分，保留一个句子的完整语义。常见切分符包括：句号、感叹号、问号、换行符等。
   2. 固定长度分割：根据embedding模型的token长度限制，将文本分割为固定长度（例如256/512个tokens），这种切分方式会损失很多语义信息，一般通过在头尾增加一定冗余量来缓解。
3. **向量化：**

   1. 向量化是一个将文本数据转化为向量矩阵的过程，该过程会直接影响到后续检索的效果。下表为主流Embedding模型。

   | 模型名称 | 描述 | 获取地址 |
   |-|-|-|
   | ChatGPT-Embedding | ChatGPT-Embedding由OpenAI公司提供，以接口形式调用。 | >>[地址](https://platform.openai.com/docs/guides/embeddings/what-are-embeddings)&lt;&lt; |
   | ERNIE-Embedding V1 | ERNIE-Embedding V1由百度公司提供，依赖于[文心大模型](https://zhida.zhihu.com/search?content_id=236592716&content_type=Article&match_order=1&q=%E6%96%87%E5%BF%83%E5%A4%A7%E6%A8%A1%E5%9E%8B&zhida_source=entity)能力，以接口形式调用。 | >>[地址](https://cloud.baidu.com/doc/WENXINWORKSHOP/s/alj562vvu)&lt;&lt; |
   | M3E | M3E是一款功能强大的开源Embedding模型，包含m3e-small、m3e-base、m3e-large等多个版本，支持微调和本地部署。 | >>[地址](https://huggingface.co/moka-ai/m3e-base)&lt;&lt; |
   | BGE | BGE由北京智源人工智能研究院发布，同样是一款功能强大的开源Embedding模型，包含了支持中文和英文的多个版本，同样支持微调和本地部署。 | >>[地址](https://huggingface.co/BAAI/bge-base-en-v1.5)&lt;&lt; |

在实际运行过程中，我们会用**同一个编码器模型**把用户的查询转换成向量，然后根据这个向量在索引中进行搜索。系统会找到最相关的前k个结果，从数据库中提取相应的文本段，然后把这些文本段作为上下文信息输入到大语言模型的提示词中。

1. <strong>数据入库：</strong>数据向量化后构建索引，并写入数据库的过程可以概述为数据入库过程，适用于RAG场景的数据库包括：FAISS、Chromadb、ES、milvus等。一般可以根据业务场景、硬件、性能需求等多因素综合考虑，选择合适的数据库。

**应用阶段：**

1. 用户提问
2. 数据检索（召回）常见的数据检索方法包括：相似性检索、全文检索等，根据检索效果，一般可以选择多种检索方式融合，提升召回率。

   - 相似性检索：即计算查询向量与所有存储向量的相似性得分，返回得分高的记录。常见的相似性计算方法包括：余弦相似性、欧氏距离、曼哈顿距离等。
   - 全文检索：全文检索是一种比较经典的检索方式，在数据存入时，通过关键词构建倒排索引；在检索时，通过关键词进行全文检索，找到对应的记录。
3. 注入PromptPrompt作为大模型的直接输入，是影响模型输出准确率的关键因素之一。在RAG场景中，Prompt一般包括任务描述、背景知识（检索得到）、任务指令（一般是用户提问）等，根据任务场景和大模型性能，也可以在Prompt中适当加入其他指令优化大模型的输出。一个简单知识问答场景的Prompt如下所示：

   ````Python
   #【任务描述】
   #假如你是一个专业的客服机器人，请参考【背景知识】，回答...
   #【背景知识】
   #{content} // 数据检索得到的相关文本
   #【问题】
   #石头扫地机器人P10的续航时间是多久？
   def question_answering(context, query):
       prompt = f"""
                   Give the answer to the user query delimited by triple backticks ```{query}```\
                   using the information given in context delimited by triple backticks ```{context}```.\
                   If there is no relevant information in the provided context, try to answer yourself, 
                   but tell user that you did not have any relevant context to base your answer on.
                   Be concise and output the answer of size less than 80 tokens.
                 """
       response = get_completion(instruction, prompt, model="gpt-3.5-turbo")
       answer = response.choices[0].message["content"]
       return answer
   ````

**Prompt的设计只有方法、没有语法，比较依赖于个人经验**，在实际应用过程中，往往需要根据大模型的实际输出进行针对性的Prompt调优。

1. LLM生成答案

prompt输入LLM进行答案生成。

### Advanced RAG

![](/assets/context-engineering/RAG/_index/03.png)
