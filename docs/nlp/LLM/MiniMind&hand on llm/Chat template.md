---
title: "Chat template"
order: 1
updated: 2025-09-24
---

## Jinja2 

```Markdown
{% ... %}：   语句/控制结构，用于流控制，for, if, set
{{ ... }}:    表达式 / 变量插值   例如：Hello, {{ name }}! 会插入变量 name 的值
{# ... #}:    注释
`-`可以用来去掉模板渲染时的空白字符（空格、换行）：
写法             作用
{% ... %}     普通语句，不控制空白
{%- ... %}    去掉语句前面的空白（包括换行）
{% ... -%}    去掉语句后面的空白
{%- ... -%}   前后都去掉空白
{{ ... }}     输出值，不控制空白
{{- ... }}    去掉表达式前面的空白
{{ ... -}}    去掉表达式后面的空白
{{- ... -}}   前后都去掉空白
```

例子：

```Python
Hello
{%- if True %}
World
{% endif %}
!
# 渲染结果
HelloWorld
!
# ========================== 
Hello
{% if True %}
World
{% endif %}
!
# 渲染结果
Hello
World
!
```

简单的修改模板

```Python
template = tokenizer.chat_template
template = template.replace("user", "robot") # 将user关键字改为robot
tokenizer.chat_template = template 
```

---

## Reference 

1. [【搭建框架必备基础】彻底搞懂Chat template](https://www.guyuehome.com/detail?id=1888166611628642305)
2.
