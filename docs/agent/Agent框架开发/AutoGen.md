---
title: "AutoGen"
order: 0
updated: 2026-03-08
---

## 核心机制 (`0.7.4`)

（1）框架结构的演进

新架构最显著的变化是引入了清晰的分层和异步优先的设计理念。

- 分层设计： 框架被拆分为两个核心模块：

  - `autogen-core`：作为框架的底层基础，封装了与语言模型交互、消息传递等核心功能。它的存在保证了框架的稳定性和未来扩展性。
  - `autogen-agentchat`：构建于 `core` 之上，提供了用于开发对话式智能体应用的高级接口，简化了多智能体应用的开发流程。 这种分层策略使得各组件职责明确，降低了系统的耦合度。
- 异步优先： 新架构全面转向异步编程 (`async/await`)。在多智能体协作场景中，网络请求（如调用 LLM API）是主要耗时操作。异步模式允许系统在等待一个智能体响应时处理其他任务，从而避免了线程阻塞，显著提升了并发处理能力和系统资源的利用效率。

（2）核心智能体组件

智能体是执行任务的基本单元。在 `0.7.4` 版本中，智能体的设计更加专注和模块化。

- **AssistantAgent (助理智能体)**： 这是任务的主要解决者，其核心是封装了一个大型语言模型（LLM）。它的职责是根据对话历史生成富有逻辑和知识的回复，例如提出计划、撰写文章或编写代码。通过不同的系统消息（System Message），我们可以为其赋予不同的“专家”角色。
- **UserProxyAgent (用户代理智能体)**： 这是 AutoGen 中功能独特的组件。它扮演着双重角色：既是人类用户的“代言人”，负责发起任务和传达意图；又是一个可靠的“执行器”，可以配置为执行代码或调用工具，并将结果反馈给其他智能体。这种设计清晰地区分了“思考”（由 `AssistantAgent` 完成）与“行动”。

（3）从 GroupChatManager 到 Team

当任务需要多个智能体协作时，就需要一个机制来协调对话流程。在早期版本中，`GroupChatManager` 承担了这一职责。而在新架构中，引入了更灵活的 `Team` 或群聊概念，例如 `RoundRobinGroupChat`。

- 轮询群聊 (RoundRobinGroupChat)： 这是一种明确的、顺序化的对话协调机制。它会让参与的智能体按照预定义的顺序依次发言。这种模式非常适用于流程固定的任务，例如一个典型的软件开发流程：产品经理先提出需求，然后工程师编写代码，最后由代码审查员进行检查。
- 工作流：

  1. 首先，创建一个 `RoundRobinGroupChat` 实例，并将所有参与协作的智能体（如产品经理、工程师等）加入其中。
  2. 当一个任务开始时，群聊会按照预设的顺序，依次激活相应的智能体。
  3. 被选中的智能体根据当前的对话上下文进行响应。
  4. 群聊将新的回复加入对话历史，并激活下一个智能体。
  5. 这个过程会持续进行，直到达到最大对话轮次或满足预设的终止条件。

通过这种方式，AutoGen 将复杂的协作关系，简化为一个流程清晰、易于管理的自动化“圆桌会议”。开发者只需定义好每个团队成员的角色和发言顺序，剩下的协作流程便可由群聊机制自主驱动。

**AutoGen Doc：https://microsoft.github.io/autogen/0.2/docs/Getting-Started**

**AutoGen 仓库：https://github.com/microsoft/autogen**

## Agent类

![](/assets/M8OebFFWjogCyZxkVBgcOdYYnpg.png)

- **ConversableAgent：** 通用类

  - AssitantAgent：子类
  - UserProxyAgent：子类

![](/assets/Qn3Sbz8RdoNfqFxCSj4cYFcon5e.png)

1. **Agent**基本属性，内容：

- `name`属性：每个Agent必须有一个属性。
- `description`属性：每个Agent必须有个自我介绍，描述自己的能干啥和一些行为模式。
- `send`方法：发送消息给另一个Agent。
- `receive`方法：接收来自另一个Agent的消息。
- `generate_reply`方法：基于接收到的消息生成回复，也可以同步或异步执行。

1. **LLMAgent**：在Agent的基础上增加给LLM用的system message。
2. **ConversableAgent**：具体实现了Agent规定的各种方法。

ConversableAgent收到一个消息之后，它会调用generate_reply去生成回复，然后调用send把消息回复给指定的接收方。同时ConversableAgent还负责实现对话消息的记录，一般都记录在ChatResult里，还可以生成摘要等。

1. **AssistantAgent，UserProxyAgent和GroupChatAgent**：在ConversableAgent的基础上添加了特定的`system_message`和[`description`](https://zhida.zhihu.com/search?content_id=240673067&content_type=Article&match_order=2&q=description&zhida_source=entity)（添加了一些基本的[prompt](https://zhida.zhihu.com/search?content_id=240673067&content_type=Article&match_order=1&q=prompt&zhida_source=entity)）。

- **决定Agent的行为模式就有几点关键：**

1. **提示词**，`system_message`，就是这个Agent的基本提示词；
2. **能调用的工具**，取决于给Agent提供了哪些工具，在AssistantAgent默认没有配置任何工具，但是提示它可以生成python代码，交给UserProxyAgent来执行获得返回，相当于变相的拥有了工具；

```Python
def my_tool_function(param1, param2):
    # 实现工具的功能
    return result
agent = ConversableAgent(...)
agent.register_function({"my_tool_function": my_tool_function})
```

1. **回复逻辑**，如果你希望在过程中掺入一点私货而不是完全交给LLM来决定，那么可以在`generate_reply`的方法中加入一点其他逻辑来控制Agent返回回复的逻辑，例如在生成回复前去查询知识库，参考知识库的内容来生成回复。

### Tip

1. 使用千问API时候，config设置：

```Python
qwen_config=[{
        "model": "qwen-max",
        "api_key": "sk-3397dabf0c864e3e922c55649beb699a",
        "base_url": "https://dashscope.aliyuncs.com/compatible-mode/v1",
        "api_rate_limit":10.0
      }]
student_agent = ConversableAgent(
    name="学生Agent",
    system_message="你是一个乐于学习的学生",
    llm_config={"config_list":qwen_config}
)
#以下设置会出现错误：
qwen_config={
        "model": "qwen-max",
        "api_key": "sk-3397dabf0c864e3e922c55649beb699a",
        "base_url": "https://dashscope.aliyuncs.com/compatible-mode/v1",
        "api_rate_limit":10.0
      }
student_agent = ConversableAgent(
    name="学生Agent",
    system_message="你是一个乐于学习的学生",
    llm_config=qwen_config
)
```

❓：运行给出warning提升，没有找到

## Executor

###  执行环境选择

1. Docker ：`DockerCommandLineCodeExecutor`

默认使用的镜像是 `python:3-slim`，可以通过将 `image` 参数传递给构造函数来自定义。

```Python
from pathlib import Path
from autogen.coding import CodeBlock, DockerCommandLineCodeExecutor
work_dir = Path("coding")
work_dir.mkdir(exist_ok=True)
with DockerCommandLineCodeExecutor(work_dir=work_dir) as executor:
    print(
        executor.execute_code_blocks(
            code_blocks=[
                CodeBlock(language="python", code="print('你好，世界！')"),
            ]
        )
    )
```

1. Local：`LocalCommandLineCodeExecutor`

```Python
from pathlib import Path
from autogen.coding import CodeBlock, LocalCommandLineCodeExecutor
work_dir = Path("coding")
work_dir.mkdir(exist_ok=True)
executor = LocalCommandLineCodeExecutor(work_dir=work_dir)
print(
    executor.execute_code_blocks(
        code_blocks=[
            CodeBlock(language="python", code="print('Hello, World!')"),
        ]
    )
)
```

1. jupyter 

- Docker中用jupyter执行：`DockerJupyterServer`

将 `custom_image_name` 参数传递给 `DockerJupyterServer`构造函数来使用自定义镜像。

```Python
from autogen.coding import CodeBlock
from autogen.coding.jupyter import DockerJupyterServer, JupyterCodeExecutor
with DockerJupyterServer() as server:
    executor = JupyterCodeExecutor(server)
    print(
        executor.execute_code_blocks(
            code_blocks=[
                CodeBlock(language="python", code="print('Hello, World!')"),
            ]
        )
    )
    
print(DockerJupyterServer.DEFAULT_DOCKERFILE)
```

- 本地运行jupyter：`LocalJupyterServer`

```Python
from autogen.coding import CodeBlock
from autogen.coding.jupyter import JupyterCodeExecutor, LocalJupyterServer
with LocalJupyterServer() as server:
    executor = JupyterCodeExecutor(server)
    print(
        executor.execute_code_blocks(
            code_blocks=[
                CodeBlock(language="python", code="print('你好，世界！')"),
            ]
        )
    )
```

- 远程运行jupyter：通过将连接信息传递给`JupyterCodeExecutor`构造函数而不是实际的服务器对象来完成的。

```Python
from autogen.coding.jupyter import JupyterCodeExecutor, JupyterConnectionInfo
executor = JupyterCodeExecutor(
    jupyter_server=JupyterConnectionInfo(host='example.com', use_https=True, port=7893, token='mytoken')
)
```

###  使用虚拟环境

```Python
from autogen.code_utils import create_virtual_env
from autogen.coding import CodeBlock, LocalCommandLineCodeExecutor
venv_dir = ".venv"
venv_context = create_virtual_env(venv_dir)
executor = LocalCommandLineCodeExecutor(virtual_env_context=venv_context)
print(
    executor.execute_code_blocks(code_blocks=[CodeBlock(language="python", code="import sys; print(sys.executable)")])
)
```

###  自定义代码执行块

通过继承 `CodeExecutor` 协议来创建自定义的代码执行器类。

```Python
import os
from typing import List
from IPython import get_ipython
from autogen import ConversableAgent
from autogen.coding import CodeBlock, CodeExecutor, CodeExtractor, CodeResult, MarkdownCodeExtractor
class NotebookExecutor(CodeExecutor):
    @property
    def code_extractor(self) -> CodeExtractor:
        # 从 markdown 块中提取代码。
        return MarkdownCodeExtractor()
    def 
__init__
(self) -> None:
        # 获取当前在此笔记本中运行的 IPython 实例。
        self._ipython = get_ipython()
    def execute_code_blocks(self, code_blocks: List[CodeBlock]) -> CodeResult:
        log = ""
        for code_block in code_blocks:
            result = self._ipython.run_cell("%%capture --no-display cap\n" + code_block.code)
            log += self._ipython.ev("cap.stdout")
            log += self._ipython.ev("cap.stderr")
            if result.result is not None:
                log += str(result.result)
            exitcode = 0 if result.success else 1
            if result.error_before_exec is not None:
                log += f"\n{result.error_before_exec}"
                exitcode = 1
            if result.error_in_exec is not None:
                log += f"\n{result.error_in_exec}"
                exitcode = 1
            if exitcode != 0:
                break
        return CodeResult(exit_code=exitcode, output=log)
```

## 用户自定义函数/工具

- <strong>自定义函数：</strong>实验性功能，目前并不是所有执行器都支持。

  - 目前只支持`LocalCommandLineCodeExecutor`。通过`functions`参数传入。实例化的executor可以通过`executor.format_functions_for_prompt()`为Agent提供规范化prompt。
  - 目前仅支持 Python。对于函数依赖包，可以用`@with_requirements`修饰器实现。
  - 函数不能依赖于任何全局变量或外部状态，因为它们会被加载为源代码。
  - [User Defined Functions | AutoGen (microsoft.github.io)](https://microsoft.github.io/autogen/docs/topics/code-execution/user-defined-functions)
- <strong>自定义工具：</strong>工具是预定义的函数，Agent可以使用它们。Agent可以调用工具来执行操作，例如搜索网络、进行计算、读取文件或调用远程 API，而不是编写任意代码。通过控制哪些工具对Agent可用，控制Agent可以执行的操作。

```Python
#注册一个计算器
# Register the tool signature with the assistant agent.
assistant.register_for_llm(name="calculator", description="A simple calculator")(calculator)

# Register the tool function with the user proxy agent.
user_proxy.register_for_execution(name="calculator")(calculator)


#用修饰器进行注册
@user_proxy.register_for_execution()  # Decorator factory for registering a function to be executed by an agent
@assistant.register_for_llm(
    name="get_weather", description="Get the current weather in a given location."
)  # Decorator factory for registering a function to be used by an agent
def preprocess(location: Annotated[str, "The city and state, e.g. Toronto, ON."]) -> str:
    return "Absolutely cloudy and rainy"
```

**注册工具和自定义函数的方法是不同的。**

## 自定义LLM

1. **兼容OpenAI API的Agent**

![](/assets/Pxzfb85wXoj7URxSTiVcqefPnle.png)

可以是云服务，也可以是本地服务。

1. **非OpenAI模型配置**

**需要遵守Autogen的`ModelClient`协议定义类，此类用于创建一个可以被OpenAIWrapper 使用的客户端。**

**中文：**

- [使用自定义模型加载代理聊天 | AutoGen (aidoczh.com)](http://www.aidoczh.com/autogen/docs/notebooks/agentchat_custom_model/)
- [Custom-Models | AutoGen (aidoczh.com)](http://www.aidoczh.com/autogen/blog/2024/01/26/Custom-Models/)

**英文：**

- [Agent Chat with custom model loading | AutoGen (microsoft.github.io)](https://microsoft.github.io/autogen/docs/notebooks/agentchat_custom_model/)
- [AutoGen with Custom Models: Empowering Users to Use Their Own Inference Mechanism | AutoGen (microsoft.github.io)](https://microsoft.github.io/autogen/blog/2024/01/26/Custom-Models/)

```Python
assistant = AssistantAgent("assistant", llm_config={"config_list": config_list_custom})
user_proxy = UserProxyAgent(
    "user_proxy",
    code_execution_config={
        "work_dir": "coding",
        "use_docker": False,  # 如果可用，请将 use_docker 设置为 True 以运行生成的代码。使用 docker 比直接运行生成的代码更安全。
    },
)
assistant.register_model_client(model_client_cls=CustomModelClient)
user_proxy.initiate_chat(assistant, message="Write python code to print Hello World!")
```

**a demo of Claude:**

- [Anthropic Claude | AutoGen (microsoft.github.io)](https://microsoft.github.io/autogen/docs/topics/non-openai-models/cloud-anthropic)

1. **使用vLLM**

- [vLLM | AutoGen (aidoczh.com)](http://www.aidoczh.com/autogen/docs/topics/non-openai-models/local-vllm)
- [vLLM | AutoGen (microsoft.github.io)](https://microsoft.github.io/autogen/docs/topics/non-openai-models/local-vllm)

1. **使用LM studio**

- [LM Studio | AutoGen (aidoczh.com)](http://www.aidoczh.com/autogen/docs/topics/non-openai-models/local-lm-studio)
- [LM Studio | AutoGen (microsoft.github.io)](https://microsoft.github.io/autogen/docs/topics/non-openai-models/local-lm-studio)

1. **如何适配openAI接口：**

- [如何以OpenAI的接口方式调用开源大模型，并且无缝支持langchain功能 - 知乎 (zhihu.com)](https://zhuanlan.zhihu.com/p/653490405#:~:text=%E5%A6%82%E4%BD%95%E4%BB%A5OpenA)
- [大模型 API 推理全指南 | OneAPI + Ollama + vLLM + ChatTool - 知乎 (zhihu.com)](https://zhuanlan.zhihu.com/p/692732617#:~:text=%E8%87%AA%E5%8E%BB%E5%B9%B4%203%20%E6%9C%88%E6%8E%A8)

##  自定义消息转换处理敏感信息

中文：[转换消息简介 | AutoGen (aidoczh.com)](http://www.aidoczh.com/autogen/docs/topics/handling_long_contexts/intro_to_transform_messages/#%E5%88%9B%E5%BB%BA%E8%87%AA%E5%AE%9A%E4%B9%89%E8%BD%AC%E6%8D%A2%E4%BB%A5%E5%A4%84%E7%90%86%E6%95%8F%E6%84%9F%E5%86%85%E5%AE%B9)

英文：[Introduction to Transform Messages | AutoGen (microsoft.github.io)](https://microsoft.github.io/autogen/docs/topics/handling_long_contexts/intro_to_transform_messages/)

非openAI模型的消息转换：[Transform Messages for Non-OpenAI Models | AutoGen (microsoft.github.io)](https://microsoft.github.io/autogen/docs/topics/non-openai-models/transforms-for-nonopenai-models/#reducing-context-sizes)

openAI模型会将agent的name也读取进模型，而非openAI模型则不会

因此需要将agent的name通过消息转换传入。

```Python
name_transform = TextMessageContentName(position="start", format_string="'{name}' said:\n")
context_handling = transform_messages.TransformMessages(transforms=[name_transform])
context_handling.add_to_agent(cathy)
context_handling.add_to_agent(joe)
```

使用的转换变得主要的地方是在群聊中，群聊管理器根据Agent的name进行使用自动选择模式（默认）。

文本压缩：

中文：[使用 LLMLingua 进行文本压缩 | AutoGen (aidoczh.com)](http://www.aidoczh.com/autogen/docs/topics/handling_long_contexts/compressing_text_w_llmligua)

英文：[Compressing Text with LLMLingua | AutoGen (microsoft.github.io)](https://microsoft.github.io/autogen/docs/topics/handling_long_contexts/compressing_text_w_llmligua)

##  LLM缓存

中：[LLM缓存 | AutoGen (aidoczh.com)](http://www.aidoczh.com/autogen/docs/topics/llm-caching)

英：[LLM Caching | AutoGen (microsoft.github.io)](https://microsoft.github.io/autogen/docs/topics/llm-caching)

```Python
from autogen import Cache

# Use Redis as cache
with Cache.redis(redis_url="redis://localhost:6379/0") as cache:
    user.initiate_chat(assistant, message=coding_task, cache=cache)

# Use DiskCache as cache
with Cache.disk() as cache:
    user.initiate_chat(assistant, message=coding_task, cache=cache)

# Use Azure Cosmos DB as cache
with Cache.cosmos_db(connection_string="your_connection_string", database_id="your_database_id", container_id="your_container_id") as cache:
    user.initiate_chat(assistant, message=coding_task, cache=cache)

```

##  ReAct

[ReAct | AutoGen (aidoczh.com)](http://www.aidoczh.com/autogen/docs/topics/prompting-and-reasoning/react#%E9%80%9A%E8%BF%87%E5%8F%AF%E6%95%99%E6%80%A7%E5%90%AF%E7%94%A8%E5%B8%A6%E6%9C%89%E8%AE%B0%E5%BF%86%E6%A8%A1%E5%9D%97%E7%9A%84-react)

[ReAct | AutoGen (microsoft.github.io)](https://microsoft.github.io/autogen/docs/topics/prompting-and-reasoning/react)

可以通过`teachability.Teachability()`模块增强 ReAct 助手的记忆能力。使得助手对同样的问题有记忆。


## 优势与局限

1. 优势

- 框架允许通过系统消息（System Message）为每个智能体赋予高度专业化的角色。
- 对于流程化任务，`RoundRobinGroupChat` 这样机制提供了清晰、可预测的协作流程。

1. 局限

- 当智能体团队的工作结果未达预期时，调试过程可能非常棘手。与传统程序不同，我们得到的不是清晰的错误堆栈，而是一长串的对话历史。这被称为“对话式调试”的难题。
