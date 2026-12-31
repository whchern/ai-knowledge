---
title: "transfomer"
order: 1
updated: 2025-08-14
---

## ModelOutput

`ModelOutput`是所有模型输出的基类, `ModelOutput` 其实就是一个有序的字典（`OrderedDict`）

```Python
# 部分代码
class ModelOutput(OrderedDict):
    def __init_subclass__(cls) -> None:
        """
        这个方法允许对 ModelOutput 的子类进行定制，使得子类在被创建时能够执行特定的操作或注册到某个系统中。
        """
        ...

    def __init__(self, *args, **kwargs):
        """
        初始化 ModelOutput 类的实例。
        """
        super().__init__(*args, **kwargs)

    def __post_init__(self):
        """
        在初始化 ModelOutput 类的实例之后执行的操作，允许进一步对实例进行处理或设置属性。子类需要用 dataclass 装饰器
        """
        ...
```

基于 `ModelOutput`，hf 预先定义了 40 多种不同的 sub-class，以下是部分类：

- `BaseModelOutput`: 该类是许多基本模型输出的基础，包含模型的一般输出，如 logits、hidden_states 等。
- `BaseModelOutputWithNoAttention`: 在模型输出中不包含注意力（attention）信息。
- `BaseModelOutputWithPast`: 包含过去隐藏状态的模型输出，适用于能够迭代生成文本的模型，例如语言模型。
- `BaseModelOutputWithCrossAttentions`: 在模型输出中包含交叉注意力（cross attentions）信息，通常用于特定任务中需要跨注意力的情况，比如机器翻译。
- `BaseModelOutputWithPastAndCrossAttentions`: 同时包含过去隐藏状态和交叉注意力的模型输出。
- `MoEModelOutput`: 包含混合专家模型（Mixture of Experts）输出的模型。
- `MoECausalLMOutputWithPast`: 混合专家语言模型的输出，包括过去隐藏状态。
- `Seq2SeqModelOutput`: 序列到序列模型输出的基类，适用于需要生成序列的模型。
- `CausalLMOutput`: 用于生成式语言模型输出的基础类，提供生成文本的基本信息。
- `CausalLMOutputWithPast`: 生成式语言模型输出的类，包含过去隐藏状态，用于连续生成文本的模型。

每个 sub-class 都需要用装饰器 `@dataclass`，以下是示例：

```Python
@dataclass
class CausalLMOutputWithPast(ModelOutput):
    loss: Optional[torch.FloatTensor] = None
    logits: torch.FloatTensor = None
    past_key_values: Optional[Tuple[Tuple[torch.FloatTensor]]] = None
    hidden_states: Optional[Tuple[torch.FloatTensor]] = None
    attentions: Optional[Tuple[torch.FloatTensor]] = None
   
# 在模型的forward函数中对输出结果进行封装以保持代码规范
class MyModel(PretrainedModel):
    def __init__(self):
        self.model = ...

    def forward(self, inputs, labels):
        output = self.model(**inputs)
        hidden_states = ...
        loss = loss_fn(outputs, labels)
        return CausalLMOutputWithPast(
            loss=loss,
            logits=logits,
            past_key_values=outputs.past_key_values,
            hidden_states=outputs.hidden_states,
            attentions=outputs.attentions,
        )
```

## PretrainModel

`PreTrainedModel` 是 Hugging Face Transformers 库中定义预训练模型的基类。它继承了 `nn.Module`，同时混合了几个不同的 mixin 类，如 `ModuleUtilsMixin`、`GenerationMixin`、`PushToHubMixin` 和 `PeftAdapterMixin`。这个基类提供了创建和定义预训练模型所需的核心功能和属性。

PreTrainModel部分代码：

```Python
class PreTrainedModel(nn.Module, ModuleUtilsMixin, GenerationMixin, PushToHubMixin, PeftAdapterMixin):
    config_class = None
    base_model_prefix = ""
    main_input_name = "input_ids"
    _auto_class = None
    _no_split_modules = None
    _skip_keys_device_placement = None
    _keep_in_fp32_modules = None
    ...

    def __init__(self, config: PretrainedConfig, *inputs, **kwargs):
        super().__init__()
        ...
        
# config_class：指向特定预训练模型类的配置文件，用于定义模型的配置。
# base_model_prefix：基本模型前缀，在模型的命名中使用，例如在加载预训练模型的权重时使用。
# main_input_name：指定模型的主要输入名称，通常是 input_ids。
# _init_weights 方法：用于初始化模型权重的方法。
```


## 参考

[LLM 学习笔记-transformers库的 PreTrainedModel 和 ModelOutput 到底是什么？](https://cloud.tencent.com/developer/article/2367010)
