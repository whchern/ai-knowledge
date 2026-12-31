---
title: "pickle(.pkl)"
order: 4
updated: 2025-10-12
---

pkl格式文件，是Python中一种用于序列化对象的文件格式，全称是pickle。它可以将Python中的任意对象转换为一种可以保存到磁盘上或通过网络传输的格式，然后再将这些对象从磁盘上读取出来或者从网络上接收过来，重新还原为原来的Python对象。这种能力使得pkl格式文件在Python编程中非常有用，尤其是在需要保存和加载复杂数据结构或自定义对象时。

**NOTE: pickle文件通常保存为二进制文件，读取的时候需要指定'rb'**

## Python 读取&存储

```Python
# pickle.dump() 用于将Python对象序列化并保存到文件中；
# pickle.load() 用于从文件中读取序列化的对象并还原为原来的Python对象。

import pickle

# 创建一个字典对象
data = {
    'name': 'Alice',
    'age': 30,
    'city': 'New York'
}

# 打开一个文件用于写入
with open('data.pkl', 'wb') as f:
    # 使用pickle.dump()将字典对象序列化并保存到文件中
    pickle.dump(data, f)
    
# 打开一个文件用于读取
with open('data.pkl', 'rb') as f:
    # 使用pickle.load()从文件中读取序列化的对象并还原为原来的Python对象
    loaded_data = pickle.load(f)

# pickle 支持 pandas DataFrame
import pandas as pd
import pickle

# 创建一个pandas DataFrame
df = pd.DataFrame({
    'name': ['Alice', 'Bob', 'Charlie'],
    'age': [25, 30, 35],
    'city': ['New York', 'Los Angeles', 'Chicago']
})

# 将DataFrame保存为pkl文件
with open('df.pkl', 'wb') as f:
    pickle.dump(df, f)

# 从pkl文件中加载DataFrame
with open('df.pkl', 'rb') as f:
    loaded_df = pickle.load(f)

# 可保存深度学习模型文件
import torch
import torch.nn as nn
import pickle

# 定义一个简单的神经网络模型
class SimpleModel(nn.Module):
    def __init__(self):
        super(SimpleModel, self).__init__()
        self.fc = nn.Linear(10, 1)

    def forward(self, x):
        return self.fc(x)

# 实例化模型并训练（此处省略训练过程）
model = SimpleModel()
# 假设model已经训练好...

# 保存模型参数到pkl文件
with open('model_params.pkl', 'wb') as f:
    pickle.dump(model.state_dict(), f)

# 从pkl文件中加载模型参数
with open('model_params.pkl', 'rb') as f:
    loaded_params = pickle.load(f)

# 实例化一个新模型并加载参数
new_model = SimpleModel()
new_model.load_state_dict(loaded_params)
```
