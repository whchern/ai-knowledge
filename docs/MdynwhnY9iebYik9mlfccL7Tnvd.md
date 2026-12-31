---
title: "项目管理"
lastUpdated: "2025-12-09"
---

## whl包


- 使用pip，conda, uv等安装软件包/依赖的时候，其从pypi网站上下载.whl文件（本质是一个zip包）
- unzip  .whl文件后将获得两个文件

  - package
  - package.dist-info
  - **安装依赖本质上是将压缩包解压到site-package目录里**
- pip 在安装的同时会安装 package.dist-info 下 METADATA 中的依赖项，这些依赖是由项目构建时候的**pyproject.toml**决定的


![](assets/NsuHb1zLfoK7MXxH55gczRuwnQg.png)


```Markdown
site-packages/          # Python 第三方包的默认安装目录
|— package/             # 实际的 Python 包代码目录（可导入模块）
|   |— __init__.py      # 包初始化文件，声明该目录为 Python 包
|   |— module1.py       # 包中的模块1，可通过 package.module1 导入
|   |— module2.py       # 包中的模块2
|   |— subpackage/      # 子包目录
|       |— __init__.py  # 子包初始化文件
|       |— submodule.py # 子包中的模块，可通过 package.subpackage.submodule 导入
|— package.dist-info/   # 包的元数据目录，由 pip 安装时自动生成
    |— METADATA         # 【核心】包的元信息文件，包含名称、版本、作者、描述、包运行所需的依赖项等
    |— INSTALLER        # 记录安装此包的工具，如 pip、conda 等
    |— RECORD           # 记录该包所有文件的路径及其哈希值，用于校验完整性与卸载
    |— REQUESTED        # （可选）表示该包是用户显式安装的（非依赖自动安装），pip >= 22.1 支持
    |— top_level.txt    # 列出该包的顶级模块名（如：package、subpackage），用于导入识别
    |— WHEEL            # 记录 wheel 包的格式版本和平台兼容性信息
    |— entry_points.txt # 定义命令行工具或插件入口，例如 [console_scripts] 下的命令
    
# METADATA 中的依赖字段    
Name: package
Version: 1.0.0
Summary: A sample Python package
Requires-Dist: requests>=2.25.0              ; 记录运行依赖：requests
Requires-Dist: click                         ; 例如命令行工具依赖
```

## 项目构建

**.whl文件构建 / python系统构建**由两部分构成：

1. frontend：提供用户接口（通常是命令行工具），调用 backend 来完成实际构建。

   - 常见 frontend：
   
     - `pip`（最常见，安装时自动调用 backend 构建 wheel）
     - `build`（官方推荐的独立构建工具，用于 `python -m build` 构建包）
     
       - **需要pip install build 安装 frontend**
     - `tox`、`flit`、`hatch` 等也能作为 frontend 使用。
2. backend：负责实际的构建逻辑（如何把源码打包成 `.whl` / `.tar.gz`）。由 `pyproject.toml` 中 `[build-system]` 指定。

   ```TOML
   [build-system] 
   requires = ["setuptools>=42", "wheel"]
   build-backend = "setuptools.build_meta"
   
   [project]
   name = "mypackage"             # 包名
   version = "0.1.0"              # 版本号
   description = "A simple demo package"  # 包简介
   readme = "README.md"           # 项目说明文件
   license = {text = "MIT"}       # 许可证（可以写 SPDX 名称）
   authors = [                    # 作者信息
     { name="Your Name", email="you@example.com" }
   ]
   # 指定 Python 版本
   requires-python = ">=3.8"
   
   dependencies = [       # 主依赖
       "requests>=2.25.1",
       "numpy>=1.19.0"
       "detr @ file://./src/package/detr",  # +本地包依赖，用于嵌入没有在pypi发布的仓库
       "requests @ git+https://github.com/requests/requests.git", # + git 嵌入git仓库
   ]
   # see more detail for toml>>https://python-poetry.org/docs/dependency-specification/#git-project
   
   [project.optional-dependencies]  # 分组依赖
   dev = [
       "black>=24.2.0",
       "gpustat",
       "ipython",
       "pre-commit",
       "ruff>=0.2.2",
       "pytest", 
   ]  # 开发环境依赖 通过 pip install .[dev] 安装分组依赖。
           
   test = ["pytest>=7.0",
           "pytest-cov"]            # 测试环境依赖
   
   [tool.setuptools.packages.find]
   where = ["src"]        # 从 src 目录开始查找包， where = ["."]直接在项目下查找
   exclude = ["cache"]    # 排除 cache 目录（如果在 src 下有）
   
   [tool.setuptools.package-data]
   "mypackage" = ["py.typed"] # 注意是包名
   # 一个空文件（或包含版权信息），放在 Python 包的根目录下。
   # 它的作用是告诉类型检查工具（如 mypy, pyright, pylance）：
   # 这个包提供了类型提示（type hints），请启用类型检查。建议代码中每个函数写类型注解。
   
   [tool.black] #代码格式化规则
   line-length = 121 # 每行最多 121 个字符
   target-version = ["py38", "py39", "py310"]  # 支持的 Python 版本，影响语法选择
   preview = true # 启用未来将默认启用的新格式化规则
   # 被称为“不妥协的 Python 代码格式化工具”。
   # 它会自动重写你的代码，使其符合统一风格，无需争论缩进、括号、换行等问题。
   # 使用方式: black .
   
   # ruff: 超快的代码 Lint（检查）与导入排序
   [tool.ruff] 
   line-length = 121
   target-version = "py38"
   
   [tool.ruff.lint] # Lint 规则选择
   select = ["A", "B", "E", "F", "I", "RUF", "W"]
   ignore = ["F722"]
   
   [tool.ruff.lint.per-file-ignores] # 文件级忽略
   "__init__.py" = ["E402", "F401"]
   
   # 如果提供命令行工具，可以这样写
   [project.scripts]
   mycli = "mypackage.cli:main"   # 安装后生成 `mycli` 命令
   ```

   ```Bash
   # 安装开发依赖
   pip install -e ".[dev]"
   
   # 提交前自动格式化和检查
   # 将 pre-commit 的脚本安装到你的 Git 钩子中，使得每次你提交代码前，
   # 都会自动运行预设的检查（如代码格式化、语法检查、安全扫描等
   pre-commit install 
   # 需要安装 pip install pre-commit
   # 需要在项目中提供 .pre-commit-config.yaml 文件
   
   # 手动运行
   black .                # 格式化
   ruff check .           # 检查错误
   ruff check --fix .     # 自动修复部分问题
   ```

   ```YAML
   # See https://pre-commit.com for more information
   # See https://pre-commit.com/hooks.html for more hooks
   exclude: ".git"
   
   repos:
     - repo: https://github.com/astral-sh/ruff-pre-commit
       rev: v0.2.2
       hooks:
         - id: ruff
           args: [ --fix, --exit-non-zero-on-fix ]
   
     - repo: https://github.com/psf/black
       rev: 24.2.0
       hooks:
         - id: black
   
     - repo: https://github.com/pre-commit/pre-commit-hooks
       rev: v4.5.0
       hooks:
         - id: check-added-large-files
         - id: check-ast
         - id: check-case-conflict
         - id: check-merge-conflict
         - id: check-toml
         - id: check-yaml
         - id: end-of-file-fixer
         - id: trailing-whitespace
   ```

   - 常见 backend：
   
     - **`setuptools`**（默认/最常见的 backend，历史最悠久）
     - `flit`（简单纯粹，适合纯 Python 包）
     - `poetry`（集成依赖管理 + 构建）
     - `hatchling`（Hatch 的构建后端）

![](assets/CCeEbeLptohYLwx9jAFc4sYDncg.png)

## 项目结构

```Markdown
mypackage/
├──.pre-commit-config.yaml # 自动运行预设的检查配置文件
├──.gitignore            # 用于告诉git哪些文件不需要跟踪
├── pyproject.toml        # 构建配置文件（PEP 621/517）
├── README.md             # 项目说明
├── LICENSE               # 开源许可证
├── CHANGELOG.md          # 更新日志（可选）
├── src/                  # 源代码目录
│   └── mypackage/        
│       ├── __init__.py   # 包初始化
│       ├── cli.py        # 命令行工具入口
│       ├── core.py       # 核心逻辑模块
│       ├── utils.py      # 工具函数
│       └── subpackage/   # 子包
│           ├── __init__.py
│           └── submodule.py
├── tests/                # 单元测试目录（与 src 平级）
│   ├── __init__.py
│   ├── test_core.py
│   └── test_cli.py
├── docs/                 # 文档目录（可选，配合 sphinx）
│   ├── conf.py
│   └── index.rst
└── examples/             # 示例代码（可选）
    └── demo.py
```

- **当开发的时候，需要运行:**

```Bash
pip install -e .
# -e 表示编辑模型，连接路径，修改后无需重新安装
```

**将项目本身安装到虚拟环境，pip本身不会把项目安装到虚拟环境，而是在虚拟环境里留下一个快捷方式，这样就可以避免项目工程包导入的路径问题。**

## 版本号规范


## UV项目管理
