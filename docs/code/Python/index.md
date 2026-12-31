---
title: "Python"
order: 2
updated: 2025-12-09
---

## Python 旁门左道

### 检查是否存在包

```Bash
def check_package(package: str)-> bool:
    import importlib.util
    return importlib.util.find_spec(package) is not None
```

### 模型数据类型设置

```Bash
getattr(torch, model_config.torch_dtype)
# model_config.torch_dtype is a str, for example "float16"、"bfloat16" or"float32"
```

### Logger str

```Bash
logger.info(f"decord: {video_path=}, {total_frames=3d}, {video_fps=4.1f}, time={time.time() - st:.3f}s")
#=3d 表示以至少 3 位宽度显示整数；
#=4.1f 表示以至少 4 位宽度、保留一位小数显示浮点数。
#INFO:root:decord:  video_path='data/video.mp4', total_frames=240, video_fps=24.0, time=0.123s
```

### os 路径

```Python
os.listdir()
```

### with open

```Python
with open('file_name', 'w') as f:
    ...
    
f = open('E:\python\python\gbk.txt', 'r', encoding='gbk')
f.read()
f.close()
```

![](/assets/WqihbAHU1oVOJixlhyZcweAcnUc.png)

### Python构建本地网站

```Python
python3 -m http.server
```

### Python上下文管理器

```Python
ctx = nullcontext() if device_type == "cpu" else torch.cuda.amp.autocast()

# Python 的 上下文管理器（context manager）是能在 with ...: 语句里使用的对象。
# nullcontext()：什么都不做的上下文管理器（__enter__ 返回参数，__exit__ 空实现）。
# torch.cuda.amp.autocast()：PyTorch 提供的 自动混合精度（AMP, Automatic Mixed Precision） 上下文管理器。
# 在 GPU 上运行时，可以自动把某些操作用 float16 / bfloat16 执行，提高速度、减少显存占用。
# 在上下文退出时，会恢复原来的精度设置。


# example
# 切换工作目录
import os

class CtxManager:
    def __init__(self, old_path):
        self.old_path = old_path
        
    def __enter__(self):
        print("enter __enter__")
        return self.old_path
        
    def __exit__(self, exc_type, exc_value, tracenack):
        os.chdir(self.old_path)
        # return 会被判断 正假
        # 当出现异常时候，python根据return做相应的处理
        # 若为正，python认为已经进行了异常处理，会执行with 外接下来的代码
        # 若为假，python抛出异常，程序停止，没有输出也是为假
       
def chage_dir(path):
    old_path = os.getcwd()
    os.chdir(path)
    return CtxManager(old_path)
    
with change_dir("/tmp") as old_dir:
    print(f"old dir: {old dir}")
    print(f"current dir: {os.getcwd()}")
print(f"After with dir is {os.getcwd()}")    

# 使用python自带contextmanager
@contextmanager
def change_dir(path):
    old_path = os.getcwd()
    os.chdir(path)
    try:
        yield old_path
    except:
        pass # 处理异常
    os.chdir(old_path)
```

### Python装饰器

```Python
# 输入为函数

import time

def decorator(func):
    def wrapper(*args, **kwargs):
        start_time = time.time()
        result = func(*args, **kwargs)
        end_time = time.time()
        print(f"{func.__name__} excution time: {end_time - start_time}s."
        return result
    return wrapper

@decorator
def square(x):
    return x * x

square(10)
# square execution time: ..s.

import functools
def timer(threshold):
    @functool.warps(func) # 使用以使得sleep_04.__name__ 输出对齐的函数名
    def decorator(func):
        def wrapper(*args, **kwargs):
            start_time = time.time()
            result = func(*args, **kwargs)
            end_time = time.time()
            if end_time-start_time>threshold:
                print(f"{func.__name__} took longer than: {threshold}s."
            return result
        return wrapper
    return decorator

@timer(0.2)
def sleep_04():
    time.sleep(0.4)

sleep_04()
# sleep_04 took longer than ..s.
```

作用：

1. 装饰器可以提升代码复用，避免代码冗余
2. 保持逻辑清晰，避免代码复杂
3. 扩展别人的函数，添加额外行为

### Python 解包

```Python
# * 解包为 list
# ** 解包为 dict
def fun(*args, **kwargs):
    ...
    # 作为参数传入

def example(name, age):
    ...
a = ("a", 30)
a_dict = {"name":"a", "age":30}
example(*a)
example(**a_dict)
```

### Python yield

### Python注释规范

| TODO | 待完成 | # TODO: 添加异常处理 |
|-|-|-|
| FIXME | 有问题，需修复 | # FIXME: 这里会崩溃 |
| HACK | 临时解决方案 | # HACK: 绕过权限检查（临时） |
| NOTE | 注意事项 | # NOTE: 输入必须是归一化的 |
| XXX | 警告：这里有严重问题 | # XXX: 内存泄漏风险！ |
| OLD | 旧代码 | # OLD: 使用了过时的API |

## [全栈算法工程师](https://space.bilibili.com/59807853/lists/621084?type=season)


## [面向cv的ffmpeg](https://space.bilibili.com/59807853/lists/545236?type=season)
