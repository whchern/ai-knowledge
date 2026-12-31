---
title: "项目管理"
lastUpdated: "2025-09-09"
---

## CMake 

### Example 1: 指纹登录系统

#### 文件结构

```Markdown
fingerprint_demo/
├── CMakeLists.txt             # 
├── include/
│   └── fingerprint_api.h      # SDK 函数声明
├── src/
│   ├── main.cpp               # 主程序入口（演示注册 + 验证）
│   ├── enroll.cpp             # 指纹注册
│   ├── verify.cpp             # 指纹验证
│   └── utils.cpp              # 辅助函数
├── lib/
│   ├── libIAFpCPPSDK.so       # .so 文件
│   ├── libzkfp-client.so
│   ├── libzkfp-server.so
│   └── ...
└── build/                     # 编译输出目录
```

#### CMakeLists.txt

CMakeLists.txt 是 CMake 构建系统的“核心配置文件”，它用一种平台无关的脚本语言告诉 CMake：

> “如何编译我的项目、链接哪些库、包含哪些头文件、生成什么目标（可执行文件或库）” 

CMakeLists.txt 就是告诉电脑：我的代码在哪、怎么编、依赖谁、生成啥。

```Plain Text
# 指定cmake的脚本
cmake_minimum_required(VERSION 3.10)

# 定义项目名称
project(fingerprint_demo)
# 完整形式
# project(fingerprint_demo VERSION 1.0.0 LANGUAGES CXX)
# 自动生成变量：
# PROJECT_NAME 项目名称
# PROJECT_SOURCE_DIR 项目源码目录，CMakeList.txt所在目录
# PROJECT_BINARY_DIR 项目编码目录，通常为/build/
# PROJECT_VERSION 项目版本号
# PROJECT_VERSION_MAJOR 项目主版本号
# PROJECT_VERSION_MINOR 次版本号
# PROJECT_VERSION_PATCH 修订号
# PROJECT_VERSION_TWEAK 额外版本号
# PROJECT_DESCRIPTION 项目描述 cmake>=3.9 需要DESCRIPTION指定
# PEOJECT_HOMEPAHE_URL 项目主页 cmake>=3.9 需要HOMEPAGE_URL指定

# 设置C++标准
set(CMAKE_CXX_STANDARD 11)

# 头文件路径，查找目录下的.h/.hpp
# 当代码中写#include "fingerprint_api.h"，编译器会寻找./include/fingerprint_api.h
include_directories(${CMAKE_SOURCE_DIR}/include)

# 库文件路径，连接器会再该目录下找.so(Linux)或.dll/.lib(window)库文件
link_directories(${CMAKE_SOURCE_DIR}/lib)
# 现代CMake更推荐target_link_directories()或直接指定完整路径

# 源文件
set(SOURCES
    src/main.cpp
    src/enroll.cpp
    src/verify.cpp
    src/utils.cpp
)

# 创建可执行文件，对源文件编译成可执行的程序，名字为fingerprint_demo
# Linux下生成 ./fingerprint_demo
# Window下生成 fingerprint_demo.exe
# 对于c++必须要有且只有一个main()函数作为调用入口
add_executable(fingerprint_demo ${SOURCES})

# 链接 SDK 动态库
# 设置路径
target_link_directories(fingerprint_demo PRIVATE
    ${CMAKE_SOURCE_DIR}/lib/compare
    ${CMAKE_SOURCE_DIR}/lib/sample
)
# 设置库
target_link_libraries(fingerprint_demo
    IAFpCPPSDK   # libIAFpCPPSDK.so
    zkfp-client
    zkfp-server
    zksensorcore
    BioInterface
    curl
    pthread
    dl
)
```

#### Inclue

fingerprint_api.h：c++头文件接口声明

```C++
#ifndef FINGERPRINT_API_H  //防止头文件被重复包含
#define FINGERPRINT_API_H

extern "C" { //使用 C 语言的链接方式
    //初始化接口函数
    int Fingerprint_Init(); 
    int Fingerprint_Free();
    int Fingerprint_GetDevInfo(int *type, char *unit, char *model);
    int Fingerprint_Cap(unsigned char *imgData);
    int Fingerprint_CodeFromImage(char *imageData, int imageLen, char *feature, int *featureLen);
    int Fingerprint_ECodeFromImage(char *imageData, int imageLen, char *feature, int *featureLen);
    int Fingerprint_Merge(unsigned char* f1, int l1,
                          unsigned char* f2, int l2,
                          unsigned char* f3, int l3,
                          unsigned char* outF, int* outLen);
    int Fingerprint_Ver11(unsigned char* f1, int l1,
                          unsigned char* f2, int l2);
    int Fingerprint_DBAdd(int id, unsigned char* feature, int featureLen);
    int Fingerprint_DBDel(int id);
    int Fingerprint_DBClear();
    int Fingerprint_Ver1N(unsigned char* feature, int featureLen, int* pID, int* pScore);
}

#endif
```

#### Build

```Bash
mkdir build && cd build
cmake .. -DCMAKE_BUILD_TYPE=Debug # debug模式
cmake --build . --target myapp  # 第一次全量编译
./myapp                         # 运行程序

# 修改某个 .cpp 文件后：
cmake --build . --target myapp  # 只编译改动部分，非常快
./myapp                         # 立即看到效果
```
