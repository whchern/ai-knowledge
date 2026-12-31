---
title: "深度学习项目模板"
lastUpdated: "2025-09-10"
---

对于package外的结构，可参考：[项目管理/python工程](/EXjMwjnEXi2jlrkdNd6cLZSJnCh)

## Src

```Markdown
src/                     # 核心源码
├── __init__.py
├── models/             # 模型定义
│    ├── __init__.py
│    └── my_model.py
├── conf/             # 模型定义
│    ├── __init__.py
│    ├── baseconf.py
│    ├── trainconf.py
│    └── modelconf.py
├── datasets/           # 数据集定义/增强
│    └── dataset_x.py
├── trainers/           # 训练循环 & Trainer类
│    └── trainer.py
├── utils/              # 工具函数
│    ├── logging.py
│    └── metrics.py     # 评估指标模块
├── losses/             # 损失函数
│    └── loss_fn.py
└── inference/          # 推理相关代码
     └── predictor.py
```

### Conf

1. Baseconf 

```Python
from abc import ABC, abstractmethod
import json
from pathlib import Path

class BaseConfig(ABC):
    @abstractmethod 
    def to_dict(self):
        pass

    def save(self, path):
        # save the config as a json file
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True) # create parent dirs if not exist
        with open(path, "w") as f: # write json file
            json.dump(self.to_dict(), f, indent=2)

    @classmethod
    @abstractmethod
    def from_dict(cls, config_dict):
        pass

    @classmethod
    def load(cls, path):
        path = Path(path)
        if not path.exists():
            raise ValueError(f"Config file {path} does not exist.")
        with open(path, "r") as f:
            config_dict = json.load(f)
        return cls.from_dict(config_dict)
```

1. Modelconf

```Python
from .base_conf import BaseConfig
from dataclasses import dataclass, asdict
from typing import Any, Dict, Optional

CONFIG_REGISTRY = {}
# 使用修饰器自动注册config
def register_model(*names):
    def decorator(cls):
        for name in names:
            CONFIG_REGISTRY[name] = cls
        return cls
    return decorator

@register_model('ACT','MyPolicy')
@dataclass #从BaseConfig继承
class ACTModelConfig(BaseConfig):
    lr: float = 1e-5 # 有默认值者可以不输入，没有则为必须输入参数
    num_queries: int = 20# = chunk_size
    kl_weight: int = 10
    hidden_dim: int = 512
    dim_feedforward: int = 3200 
    lr_backbone: float = 1e-5
    backbone: str = 'resnet18'
    enc_layers: int = 4
    dec_layers: int = 7
    nheads: int = 8
    camera_names: list[str] # changed depending at task
    vq: bool = False
    vq_class: Optional[str] = None
    vq_dim: Optional[int] = None
    action_dim: int = 6
    no_encoder: bool = False
    enable_lstm: bool = True

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, config_dict: Dict[str, Any]) -> 'ACTModelConfig':
        return cls(**config_dict)
        
@dataclass
class TrainConfig(BaseConfig):
    is_eval: bool = False
    onscreen_render: bool = False
    ckpt_dir: str = './logs/default' # ./logs/task_name+timestamp/
    policy_class: str = 'MyPolicy'
    task_name: str
    batch_size: int = 32
    sequence_length: int = 20
    seed: Optional[int] = None
    num_steps: int = 10000
    lr: float = 1e-5
    lr_backbone: float = 1e-5
    load_pretrain: bool = False
    load_pretrain_path: Optional[str] = None
    eval_every: int = 500
    validate_every: int = 500
    save_every: int = 500
    resume_ckpt_path: Optional[str] = None
    skip_mirrored_data: bool = False
    actuator_network_dir: Optional[str] = None
    history_len: int = 1
    future_len: int = 8
    prediction_len: int = 20
    train_batch_size: int = 32
    val_batch_size: int = 32
    sequence_length_train: int = 20
    sequence_length_val: int = 20
    temporal_agg: bool = False
    state_dim: int = 6

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, config_dict: Dict[str, Any]) -> 'TrainConfig':
        return cls(**config_dict)

# 整合输入，分流输出
@dataclass
class FullConfig(BaseConfig):
    model_cls: Type[BaseConfig]
    train_cls: Type[TrainConfig]

    def get_config(self, args: Dict[str, Any]) -> Tuple[BaseConfig, TrainConfig]:
        model_config = self.to_model_config(args)
        train_config = self.to_train_config(args)
        return model_config, train_config

    def to_model_config(self, args: Dict[str, Any]) -> BaseConfig:
        model_fields = {f.name for f in fields(self.model_cls)}
        model_kwargs = {k: v for k, v in (args or {}).items() if k in model_fields}
        return self.model_cls(**model_kwargs)

    def to_train_config(self, args: Dict[str, Any]) -> TrainConfig:
        train_fields = {f.name for f in fields(self.train_cls)}
        train_kwargs = {k: v for k, v in (args or {}).items() if k in train_fields}
        return self.train_cls(**train_kwargs)

    def to_dict(self):
        return {"args": self.extra_args}

    @classmethod
    def from_dict(cls, config_dict: Dict[str, Any]) -> 'FullConfig':
        return cls(extra_args=config_dict.get("args", {}))
```

1. field与fields

```Python
# field() 函数 定义单个 dataclass 字段的元数据/行为 类属性赋值
# fields() 函数 获取某个 dataclass 实例或类的所有字段信息 外部调用

# 设置默认值，主要用于可变对象：list, dict
field(
    default=...,  # 设置默认值，不能设置可变对象:list,dict,set
    default_factory=..., #设置一个无参函数（工厂函数），用于在每次创建实例时生成字段的默认值
    repr=True, # 否包含在自动生成的 __repr__() 输出中
    compare=True, # 是否参与自动生成的 __eq__(), __lt__(), __le__() 等比较方法
    hash=None, # 是否参与自动生成的 __hash__() 方法
    init=True, # 否包含在自动生成的 __init__() 方法参数中
    metadata=None #存储自定义元数据（任意字典），供外部工具、框架或你自己使用
)

# 示例
@dataclass
class Person:
    friends: list = field(default_factory=list)  # 每次新建 [] 
    scores: dict = field(default_factory=dict)   # 每次新建 {}
    created_at: datetime = field(default_factory=datetime.now)  # 每次调用 now()

@dataclass
class User:
    username: str
    password: str = field(repr=False)  # 隐藏敏感信息
u = User("alice", "secret123")
print(u)  # 输出：User(username='alice') ← password 不显示

@dataclass
class Counter:
    count: int = 0
    created_at: datetime = field(init=False)  # 不作为 __init__ 参数

    def __post_init__(self):
        self.created_at = datetime.now()  # 在初始化后设置
# 使用：
c = Counter(10)  # ✅ 只传 count，created_at 在 __post_init__ 中设置
print(c.created_at)

@dataclass
class FieldConfig:
    name: str = field(metadata={"label": "姓名", "max_length": 50})
    age: int = field(metadata={"label": "年龄", "min_value": 0})

# 获取元数据：
for f in fields(FieldConfig):
    print(f"{f.name}: {f.metadata}")

# 用于获取某个 dataclass 类或实例的所有字段定义
# （返回一个元组，每个元素是 Field 对象）, 用于动态遍历字段
for f in fields(cfg):
    value = getattr(cfg, f.name)
    print(f"{f.name} = {value} (type: {f.type}, default: {f.default})")
    if f.metadata:
        print(f"  metadata: {f.metadata}")
    f.name        # 字段名
    f.type        # 类型注解
    f.default     # 默认值
    f.default_factory  # 默认工厂函数
    f.repr        # 是否包含在 repr
    f.compare     # 是否参与比较
    f.metadata    # 自定义元数据字典
    
```

### BaseModel

```Python
import torch
import torch.nn as nn
from pathlib import Path
from abc import ABC, abstractmethod
from typing import Type, Any, Dict

from base_config import BaseConfig  # 你已有的 config 抽象基类


class BaseModel(nn.Module, ABC):
    """
    所有深度学习模型的基类，统一提供：
    - config 绑定
    - 保存 / 加载接口
    - 从 config 或 checkpoint 构建的工厂方法
    """
    config_cls: Type[BaseConfig] = None  # 子类需指定对应的 config 类型

    def __init__(self, config: BaseConfig):
        super().__init__()
        self.config = config

    # ============ 抽象接口 ============
    @abstractmethod
    def forward(self, *inputs, **kwargs) -> Any:
        """每个模型必须实现 forward"""
        pass

    # ============ 工厂方法 ============
    @classmethod
    def from_config(cls, config: BaseConfig) -> "BaseModel":
        """根据配置对象初始化模型"""
        return cls(config)

    @classmethod
    def from_pretrained(cls, model_dir: str) -> "BaseModel":
        """
        从 checkpoint 文件夹恢复模型
        - 读取 config.json
        - 构建模型
        - 加载 model.pt
        """
        model_dir = Path(model_dir)
        config = cls.config_cls.load(model_dir / "config.json")
        model = cls.from_config(config)

        state_dict = torch.load(model_dir / "model.pt", map_location="cpu")
        model.load_state_dict(state_dict)
        return model

    # ============ 保存接口 ============
    def save_pretrained(self, save_dir: str):
        """
        保存模型到指定文件夹
        - 保存 config.json
        - 保存 model.pt
        """
        save_dir = Path(save_dir)
        save_dir.mkdir(parents=True, exist_ok=True)

        # 保存权重
        torch.save(self.state_dict(), save_dir / "model.pt")

        # 保存 config
        self.config.save(save_dir / "config.json")

    # ============ 辅助 ============
    @property
    def config_dict(self) -> Dict[str, Any]:
        """返回 dict 格式的 config"""
        return self.config.to_dict()

```
