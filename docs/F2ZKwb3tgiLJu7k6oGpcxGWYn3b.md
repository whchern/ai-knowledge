---
title: "包管理"
lastUpdated: "2025-12-14"
---

**基本原理**：在 Python 里面，一个 `.py` 文件可以称为模块，包含了 `init.py` 文件的称为包。
当一个模块被执行时，
1. 首先会在 sys.modules 中搜索，如果 sys.modules 缓存中存在，则将缓存映射的内容直接返回
2. 如果缓存中没有，Python 会继续搜索其内置模块列表，这些模块是 Python 预先安装的，是 Python 的标准库
3. 若内置模块没有，Python 会从 `sys.path` 给出的路径去找在模块中引入的包或其它模块，如果找不到，程序就会报错。


参考：

1. https://zhuanlan.zhihu.com/p/145903888
2. https://zhuanlan.zhihu.com/p/87238803

```Python
"""这是PEP 8建议的导入模块标准"""
# 内置模块
import os
import time
# 第三方模块
import flask
# 本地模块
from test import test1

```

## 绝对导入

绝对导入是默认的导入方式，因为它更常见，并且它有相对导入的所有功能。

```Markdown
# 包布局
package/
    __init__.py
    subpackage1/
        __init__.py
        moduleX.py
        moduleY.py
    subpackage2/
        __init__.py
        moduleZ.py
        moduleA.py
```

```Python
# 语法
import <>
from <> import <>

import package.subpackage1.moduleX as moduleX
from package.subpackage1 import moduleY
from subpackage2 import moduleZ

#在当前模块中引入同级别的模块或者同级别的包下的模块的时候，最好把导入路径写完整。
# 例如在 moduleX 模块中引入了同一级别的 moduleY

# moduleX.py
import moduleY

# moduleA.py
import package.subpackage1.moduleX
"""
执行 python moduleA.py 会提示 ModuleNotFoundError: No module named 'moduleY'。
因为执行模块 moduleA 的路径是D:/top/package（D:/top 是示例程序在我本机的目
录），导入语句import moduleY 将会被解析并定位到 D:/top/package/moduleY.py，很明显这个路径不存在。
把模块 moduleX 中的 import moduleY 改成 import package.subpackage1.moduleY 或 
from package.subpackage1 import moduleX 就可以正常运行。
"""

# 不足
# 导入同一个包下的模块需要写完整的导入路径，如果层级很深，这个路径会显得很长。
# 假如要改变层级较高的包名，比如顶级包，那么所有导入路径都要改。
```

## 相对导入

1. 同一个包下的模块可以很方便的相互引用。
2. 顶层包的包名改了，包下的模块的相对导入的语句基本不用改。

```Python
# 相对导入只能使用 from <> import <> 语法,
# 并且使用 . 作为前导 

from .moduleY import spam
from .moduleY import spam as ham
from . import moduleY
from ..subpackage1 import moduleY
from ..subpackage2.moduleZ import eggs
from ..moduleA import foo
```

### 限制条件

**相对导入只适用于顶级包内的模块**

在模块里可通过属性 `package` 获取自身的包信息，即该模块所在包的结构，诸如 `XXX`、`XXX.YYY.ZZZ` 等形式，第一个节点就是顶层包，如果 `package` 为 `None` 表示该模块是顶层模块。

```Python
# 在模块 moduleY 中引入 subpackage2 包下的 moduleZ 模块：
# moduleY.py
from ..subpackage2 import moduleZ

#执行文件 moduleA.py 的代码：
# moduleA.py
import subpackage1.moduleY

# 执行 python moduleA.py 会引发 ValueError: attempted relative import beyond top-level package 异常。
# 因为模块 moduleY 所在的顶级包是 subpackage1，而 subpackage1 包下不存在子包 subpackage2。
```

**使用了相对导入的模块文件不能作为顶层执行文件**

```Python
# 对于下面moduleX.py 的代码，执行 python moduleX.py 将会引发 
# ModuleNotFoundError: No module named '__main__.moduleY'; '__main__' is not a package 异常。

# moduleX.py
from .moduleY import *
```

## \_\_init\_\_.py

从一个package里面调用module的时候，该\_\_init\_\_.py文件内的代码会被首先执行

- 在构建包时候作用：

  1. 包初始化
  2. 包接口管理
  3. 包的信息

```Python
# 包结构
# packageA/
# │── __init__.py
# │── moduleA.py

# __init__.py
# 包信息
__version__ = "1.0.0"
__author__ = "bocai"

# 包接口管理
from . import moduleA
from .moduleA import x
# 定义from packageA import * 导入包
__all__ = ["x", "moduleA"]

# 包初始化
print("init package")
# 定义环境变量
# 配置log
# ..

# module.py
x = "moduleA is import"
class moduleA:
    ...

# test.py
import packageA
from packageA import *
print(x)
print(packageA.__version__)
print(packageA.__author__)
# output： 
# init package
# moduleA is import
# 1.0.0
# bocai
```

## Python 包构建与发行
