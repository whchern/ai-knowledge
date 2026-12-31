---
title: "变量管理"
lastUpdated: "2025-12-09"
---

## TOML

通常使用 TOML 或者 .env 文件记录敏感信息，例如数据库，API信息等，因为可执行文件内置这些信息在项目管理的时候容易泄漏敏感信息（push github等）

```TOML
# TOML文件的字典格式，解析后会变成{key:value,...}的格式
# 当出现 
[dict]
key.subkey = ""
# 的格式，会被解析成嵌套字典 dict = {key:{subkey:...},...}
[dict.key] #下的内容同理也是key的嵌套字典
subkey = ""
[[list]] # 则是列表中的字典，即 list = [{}, {}, ...]
dict1_key = ""
# 注意，toml文件字符串可用单引号或者双引号，但是字符包含转义则必须使用双引号
```

## .env

关于.env 查看 https://www.bilibili.com/video/BV1Vj42197kj/?vd_source=4cb5d16c51bc8e4e6aa6a2e79c317041
