---
title: "HDF5"
order: 0
updated: 2025-10-12
---

## 数据结构

一个HDF5文件是一种存放两类对象的容器：dataset和group。 

- Dataset是类似于数组的数据集
- group是类似文件夹一样的容器，存放dataset和其他group。

在使用h5py的时候需要牢记一句话：**groups类比词典，dataset类比Numpy中的数组。**

HDF5的dataset虽然与Numpy的数组在接口上很相近，但是支持更多对外透明的存储特征，如数据压缩，误差检测，分块传输。

![](/assets/RMNebOlRFoXaTmxclUgcfTAYnvc.png)

> h5py是Python中用于读取和写入HDF5文件格式数据的软件包，HDF指的是层次型数据格式（HDF: Hierarchical Data Format），主要用于存储和管理大数据集和复杂数据对象的工具。存储后数据后缀为 **.hdf5**

```Bash
pip install h5py
```

## Python读取&存储

| **mode** | **说明** |
|-|-|
| r | 只读，文件必须存在 |
| r+ | 读 / 写，文件必须存在 |
| w | 创建文件，**已经存在的文件会被覆盖掉** |
| w- / x | 创建文件，文件如果已经存在则出错 |
| a | 打开已经存在的文件进行读 / 写，如果不存在则创建一个新文件读 / 写（默认） |

```Python
import h5py

# 创建HDF5文件
with h5py.File('data.h5', 'w') as f:
    # 创建一个group
    grp = f.create_group('my_group')
    # 创建一个dataset
    dset = f.create_dataset('mydataset', (100,), dtype='i')
    # 填充dataset
    dset[...] = range(100)
    # group内创建一个dataset
    subdset = grp.create_group('mysubdataset')
    # with 语句会自动关闭文件

# example
file = h5py.File("myh5py1.h5", "w")
my_group_1 = file.create_group("my_group_1")
my_group_1.create_dataset(“name1”, data=feature1)

my_group_2 = file.create_group("my_group_2")
my_group_2.create_dataset(“name2”, data=feature2)
file.close()
# 结果：
# -myh5py1
#     -my_group_1
#         -name1
#     -my_group_2
#         -name2

# 读取HDF5文件
with h5py.File('data.h5', 'r') as f:
    # 读取名为“mydataset”的dataset
    dset = f['mydataset']
    # 打印dataset的所有属性
    print(dset.attrs.keys())
    # 打印dataset的形状和数据类型
    print(dset.shape, dset.dtype)
    # 打印dataset的所有值
    print(dset[...])
    
# example
f = h5py.File("myh5py1.h5", "r")
for key in f.keys():
    print(f[key].name)  #获得名称，相当于字典中的
    keyprint(f[key][:])  #获得特征值，相当于字典中的value，现在的h5py已经不支持“f[key].value”。
```
