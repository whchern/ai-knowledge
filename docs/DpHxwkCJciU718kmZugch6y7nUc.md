---
title: "调试"
lastUpdated: "2025-12-09"
---

### Python 调试

```Python
# pdb(Python Debugger)： python自带调试器

# 非入侵
python -m pdb script.py

# 入侵式
import pdb;pdb.set_trace()
#---------------------------
# 在命令行下看到提示
> (Pdb)
#---------------------------
# 查看代码命令：（list）
> l #
# 查看当前位置前后11行源代码（多次会翻页）
# 当前位置在代码中会用-->这个符号标出来
> ll
# 查看当前函数或框架的所有源代码
#---------------------------
# 断点命令：（break)
> b
> b line_number 
> b script:line_number 
> b function_name
# script文件名，断点添加到哪个文件，如test.py
# line_number断点添加到哪一行
# function_name：函数名，在该函数执行的第一行设置断点
# 不带参数表示查看断点设置
# 带参则在指定位置设置一个断点
#---------------------------
# 临时断点命令：（tmp break）
> tbreak
> tbreak line_number 
> tbreak script:line_number 
> tbreak function_name
# 临时断点执行一次后时自动删除
#---------------------------
# 清除断点：（clear）
> cl
> cl script:line_number 
> cl bpnumber [bpnumber ...]
# bpnumber 断点序号（多个以空格分隔）
# 不带参数用于清除所有断点，会提示确认（包括临时断点）
# 带参数则清除指定文件行或当前文件指定序号的断点
#---------------------------
# 打印变量：（print）
> p expression
# expression Python表达式
#---------------------------
# 逐行调试命令
> s # 执行下一行（能够进入函数体） step
> n # 执行下一行（不会进入函数体） next
> r # 执行下一行（在函数中时会直接执行到函数返回处） return
#---------------------------
# 非逐行调试命令,
> c # 持续执行下去，直到遇到一个断点 continue 
> unt line_number # 持续执行直到运行到指定行（或遇到断点） until
> j line_number # 直接跳转到指定行（注意，被跳过的代码不执行）jump
#---------------------------
# 打印变量类型
> whatis expression
# 打印表达式的类型，常用来打印变量值
#---------------------------
# 启动交互式解释器
> interact
# 启动一个python的交互式解释器，使用当前代码的全局命名空间（使用ctrl+d返回pdb)
#---------------------------
# 打印堆栈信息
> w
# 打印堆栈信息，最新的帧在最底部。箭头表示当前帧
#---------------------------
# 退出
> q
```

reference:

[10分钟教程掌握Python调试器pdb](https://zhuanlan.zhihu.com/p/37294138)
