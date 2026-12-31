---
title: "torch.nn.Module"
order: 0
updated: 2025-08-28
---

## \_\_call\_\_() 与 forward()

1. `forward(self, *input)`

   - 作用：定义神经网络的前向传播逻辑
2. `call(self, *input, **kwargs)`

   - 作用：是 `nn.Module` 的默认调用入口
   - 在调用 `forward`的同时完成很多额外工作：
   
     - 调用 `forward`
     - 启用自动微分（`torch.autograd`）
     - 执行 `forward_pre_hook` 和 `forward_hook`
     - 处理 `training` 模式（`model.train()` / `model.eval()`）
     - 支持 `torch.jit.script` 等高级功能

| 方法 | 能否被用户直接调用 | 作用 | 是否需要重写 |
|-|-|-|-|
| **forward()** | ❌ 不建议直接调用 | 定义前向传播逻辑 | ✅ 必须由用户实现 |
| **\_\_call\_\_()** | ✅ 可以（但通常不显式调用） | 包装forward，并添加自动微分、hook 等功能 | ❌ 不能重写 |

> 调用顺序`model(input)` →  `__call__(input)` → `pre-hooks`  → `forward(input)`  →  `post-hooks` → `(output)`
