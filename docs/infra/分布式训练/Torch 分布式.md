---
title: "Torch 分布式"
order: 0
updated: 2025-12-29
---

## [Pytorch 分布式通信原语](https://zhuanlan.zhihu.com/p/478953028)

### 初始化

```Python
import torch
torch.distributed.init_process_group 
"""
pytorch中在分布式通信原语使用之前，需要对分布式模块进行初始化。
env value
MASTER_ADDR 主节点（rank0）ip地址 
MASTER_PORT 主节点端口号
NCCL_DEBUG 设置不同的日志级别
NCCL_DEBUG=WARN     仅显示警告和错误信息（默认）
NCCL_DEBUG=INFO     显示基本信息（如通信拓扑、使用的算法）
NCCL_DEBUG=TRACE    详细记录 NCCL 内部操作（如数据发送/接收）
NCCL_DEBUG=VERSION  仅显示 NCCL 版本信息
NCCL_DEBUG=INIT     仅显示 NCCL 初始化信息
"""

import torch.distributed as dist
def init_process(rank_id, size, fn, backend='gloo'):
    """ Initialize the distributed environment. """
    os.environ['MASTER_ADDR'] = '127.0.0.1'
    os.environ['MASTER_PORT'] = '29500'
    dist.init_process_group(backend, rank=rank_id, world_size=size)
    fn(rank_id, size)
"""
支持多种后端（Backend）：
    gloo（CPU/GPU，适合小规模集群）
    nccl（NVIDIA Collective Communication Library，NVIDIA GPU 专用，高性能）
    mpi（需要 MPI 环境，适合超级计算机）
rank: 节点id
world_size: 总进程数
"""
"""
| Backend |                    Comm. Functions                    | Optimized for | Float32 | Float16 |
|:-------:|:-----------------------------------------------------:|:-------------:|:-------:|:-------:|
| MPI     | All                                                   | CPU, GPU      | Yes     | No      |
| GLOO    | All (on CPU), broadcast & all-reduce (on GPU)         | CPU           | Yes     | Yes     |
| NCCL    | broadcast, all reduce, reduce and all gather (on GPU) | GPU only      | Yes     | Yes     |
(Pytorch默认下载NCCL与GLOO)
PyTorch (built from source) comes with `NCCL and GLOO pre-installed`, 
so it can be more convenient for a user to use one of those two. 
Otherwise, MPI needs to be compiled and installed on the machine.
"""
```

### P2P communication

![](/assets/YmsIbCyP8oh7qhx65zOcdWJ6nBf.png)

```Python
def run(rank_id, size):tensor = torch.zeros(1)
    if rank_id == 0:
        tensor += 1 # Send the tensor to process 1
        dist.send(tensor=tensor, dst=1)
        print('after send, Rank ', rank_id, ' has data ', tensor[0])
        dist.recv(tensor=tensor, src=1)
        print('after recv, Rank ', rank_id, ' has data ', tensor[0])
    else:
        # Receive tensor from process 0
        dist.recv(tensor=tensor, src=0)
        print('after recv, Rank ', rank_id, ' has data ', tensor[0])
        tensor += 1
        dist.send(tensor=tensor, dst=0)
        print('after send, Rank ', rank_id, ' has data ', tensor[0])
        
"""
pytorch 中通过torch.distributed.send(tensor, dst, group=None, tag=0) 和
torch.distributed.isend(tensor, dst, group=None, tag=0) 来实现tensor的发送，
其中send是同步函数，isend是异步函数；
tensor：要发送的数据
dst：目标rank，填写目标rank id即可
pytorch中通过torch.distributed.recv(tensor, src=None, group=None, tag=0)和
torch.distributed.irecv(tensor, src=None, group=None, tag=0)来实现tensor的接收，
其中recv是同步函数，irecv是异步函数；
tensor：接收的数据
src：接收数据来源的rank id
"""

# 任务启动
if __name__ == "__main__":
    import torch.multiprocessing as mp
    size = 2
    processes = []
    mp.set_start_method("spawn")
    #使用torch.multiprocessing来启动多进程
    """
    指定创建child process的方式，可选的值为fork、spawn和forkserver。
    使用spawn，child process仅会继承parent process的必要resource，
    file descriptor和handle均不会继承。
    """
    for rank in range(size):
        p = mp.Process(target=init_process, args=(rank, size, run)) 
        #multiprocessing.Process(group=None, target=None, name=None, args=(), kwargs={}, *, 
        #                        daemon=None)
        p.start()
        processes.append(p)
        
    for p in processes:
        p.join()
       
```

### collective communication

- **broadcast**

  ![](/assets/IhUGbKLWEoWK2Vxmi8vcWLqQntb.png)

  - **Rank0节点广播到所有0-3所有节点**
  - 在pytorch中通过`torch.distributed.broadcast(tensor, src, group=None, async_op=False)` 来broadcast通信。
  
    - 参数tensor在src_rank（主节点）是待广播的数据，它的值会被发送到组内的所有其他进程。，非 src 进程tensor是一个空的容器，用于接收来自 src 进程的数据。
    - 参数src设置在哪个rank进行broadcast，默认为rank 0；
    - `group`：指定通信组（默认是 `None`，即全局进程组）。
    - `async_op`：若为 `True`，返回一个 `Work` 对象，需调用 `wait()` 等待异步操作完成。
- **scatter**

  ![](/assets/GrPWbzQCaoDt7DxeIXBcLfa8ngc.png)

  - **rank0上的list分发到0-3节点**
  - 在pytorch中通过`torch.distributed.scatter(tensor, scatter_list=None, src=0, group=None, async_op=False)` 来实现scatter通信。
  
    - 参数tensor在src_rank（主节点）是待广播的数据，它的值会被发送到组内的所有其他进程。，非 src 进程tensor是一个空的容器，用于接收来自 src 进程的数据。
    - scatter_list为进行scatter计算tensor list。
    - 参数src设置哪个rank进行scatter，默认为rank 0；
- **gather**

  ![](/assets/PGtBbN80foVc90xoY1gcj48bnec.png)

  - **其他节点汇集到rank0**
  - 在pytorch中通过`torch.distributed.gather(tensor, gather_list=None, dst=0, group=None, async_op=False) `来实现gather的通信；
  
    - 参数tensor是所有rank的input tensor
    - gather_list：仅在目标进程（dst）上使用，用于存储收集到的所有 tensor
    - dst为汇聚目标节点
- **reduce**

  ![](/assets/NjIzbB8oQoGBmTxztYccgYEKnth.png)

  - **汇集后在rank0节点运算**
  - 在pytorch中通过`torch.distributed.reduce(tensor, dst, op=&lt;ReduceOp.SUM: 0>, group=None, async_op=False)`来实现reduce通信；
  
    - 参数tensor是需要进行reduce计算的数据，对于dst_rank来说，tensor为最终reduce的结果
    - 数dist设置目标rank的ID
    - 参数op为reduce的计算方式，pytorch中支持的计算方式有SUM, PRODUCT, MIN, MAX, BAND, BOR, and BXOR
- **all-gather**

  ![](/assets/I8ZybYJkZoTsPdx7p82cmeEXnge.png)

  - `torch.distributed.all_gather(tensor_list, tensor, group=None, async_op=False)`
- **all-reduce**

  ![](/assets/AllybHoOho6jj7xLbHHcnyPHnrg.png)

  - `torch.distributed.all_reduce(tensor, op=&lt;ReduceOp.SUM: 0>, group=None, async_op=False) `

## Amp, automatic mixed precision 自动混合精度

![](/assets/UbTzbpgnJo7UCox6OV5c5VQPnuP.png)

```Python
# with torch.autocast(device_type="cuda"):
with torch.cuda.amp.autocast():

import torch
from torch.cuda.amp import autocast, GradScaler

model = MyModel().cuda()
optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)
loss_fn = torch.nn.CrossEntropyLoss()

# GradScaler: 负责 loss scaling，避免 FP16 梯度 underflow
scaler = GradScaler()

for epoch in range(num_epochs):
    for input, target in dataloader:
        input, target = input.cuda(), target.cuda()

        optimizer.zero_grad()

        # ========================
        # Forward (混合精度计算)
        # ========================
        with autocast():
            # FP16/bfloat16: 绝大多数算子 (matmul, conv 等)
            # FP32: 数值敏感算子 (softmax, norm, 部分 reduce)
            output = model(input)

            # loss: 通常在 FP32 计算，避免数值不稳定
            loss = loss_fn(output, target)

        # ========================
        # Backward
        # ========================
        # scaler.scale(loss):
        #   - 作用: 将 loss 乘以 scale_factor (初始一般是 2^16)
        #   - 目的: 避免 FP16 梯度 underflow (过小变成 0)
        #   - 精度: loss 是 FP32，乘以 scale_factor 后仍是 FP32
        #
        # backward():
        #   - 作用: 根据 scaled loss 反传，得到 "scaled FP16 梯度"
        #   - 精度: 梯度此时是 FP16 (scaled)
        scaler.scale(loss).backward()

        # ========================
        # Optimizer Step
        # ========================
        # scaler.step(optimizer):
        #   内部步骤：
        #   (1) unscale: 把 scaled FP16 梯度还原成 FP32 梯度
        #   (2) 检查是否溢出 (NaN/Inf)，若溢出则跳过 step
        #   (3) 用 FP32 master 权重做更新 (AdamW/SGD 等始终 FP32)
        #   (4) 更新后，将 FP32 master 权重 cast 回 FP16 给 model.parameters()
        scaler.step(optimizer)

        # ========================
        # Update scaler
        # ========================
        # scaler.update():
        #   - 如果溢出，降低 scale_factor (比如除以 2)
        #   - 如果稳定一段时间没溢出，增大 scale_factor (比如乘 2)
        #   - 目的: 动态寻找合适的 scale_factor
        scaler.update()

```

## 并行策略

### **并行策略的区别**

| 类型 | 英文名 | 说明 |
|-|-|-|
| TP | Tensor Parallelism | 张量级切分，拆模型参数 |
| PP | Pipeline Parallelism | 流水线并行，将模型按层划分多个阶段 |
| DP | Data Parallelism | 数据并行，复制模型到每个设备 |
| SP | Sequence Parallelism | 序列并行，拆输入序列长度 |
| CP | Context Parallelism | 序列并行，拆输入序列长度 |

### 梯度同步策略

[分布式训练中All-Reduce、All-Gather、Reduce-Scatter原理介绍](https://zhuanlan.zhihu.com/p/17201336684)

1. [**Ring All-reduce**](https://zhuanlan.zhihu.com/p/504957661) **= reduce-scatter + all gather**

   1. reduce-scatter
   
      
      
      ![通过环状通信实现 reduce-scatter](/assets/PmaAbP3XVoB2ewx2gxccefcdnTg.png)
      
      
      ![经过四次reduce-scatter之后，每个节点都拥有某一块位置的全量数据，接下来要做的就是把每个数据块的值同步到每个节点。](/assets/XlEobT3P8oTANKxTwCyc8m0Inab.png)
      
      
   2. all-gather
   
      ![](/assets/UUKHbVoqFoo90CxEkJgctVpenAd.png)
   3. Ring All-Reduce

![all-reduce 可以通过 reduce-scatter 和 all-gather 这两个更基本的集群通信操作来实现。基于 ring 状通信可以高效的实现 reduce-scatter 和 all-gather](/assets/Qp9RbUjZgoCP3oxlhuVcnUTFnTd.png)

1. **参数服务器，Parameter Server**

   ![参数同步策略](/assets/MSkrbdkYxoZ2yWxcQspcQVLTnKe.png)

   ![将训练拆分为一个master节点和多个worker节点，其中worker节点每轮迭代执行：从master pull参数 -> 加载训练数据 -> 计算梯度训练 -> push梯度到master -> 等待master完成一次全worker同步](/assets/Yf5Hb4lWXoQIHSxXfWIcH0rXnAb.png)

   - 这种简单的”同步阻断”训练会导致同步时间占比较大，反而降低了计算效率，因此基于上面的流程又有了”异步非阻断式”训练过程，即每个worker用本地模型参数完成了多次梯度的计算后再重新pull模型参数。

## DP, Data Parallel

`torch.nn.DataParallel` (DP)

```Python
torch.nn.DataParallel(module, device_ids=None, output_device=None, dim=0)
# module：模型
# device_ids：为一个list，默认为所有可操作的devices。
# output_device：为需要输出汇总的指定GPU，默认为device_ids[0]
# dim：(可选) 指定用于分配数据的维度，默认是 0，表示在 batch 维度上进行分配。
```

- 原理：模型拷贝replica，数据split，单进程、多线程，仅在单机多卡上有效。

  - 前向传播时，数据被自动切分到各GPU，模型在每个GPU上复制一份。
  - 反向传播时，梯度汇总到主GPU（`device[0]`）并更新模型，再同步到其他GPU。
  - 模型的参数和缓冲区都要放在**`device_ids[0]`**上。在执行**`forward`**函数时，模型**会被复制到各个GPU上<strong>，对模型的属性进行更新并不会产生效果，因为前向完后各个卡上的模型就被销毁了。</strong>只有在`device_ids[0]`上对模型的参数或者buffer进行的更新才会生效！**

  ```Python
  net = torch.nn.DataParallel(model, device_ids=[0, 1, 2])
  output = net(input_var)  # input_var can be on any device, including CPU
  ```

## DDP, DistributedDataParallel

`torch.nn.parallel.DistributedDataParallel` (DDP)

- 单机/多机-多进程，`torch.nn.parallel.DistributedDataParallel`中的每一个模型是由一个独立的`Process`来控制的，使用 DistributedDataParallel 时，会在每个进程为模型参数、模型梯度、优化器状态分配内存，并在训练过程中同步地更新这些数据。
- DDP在实现**数据并行的同时兼容模型并行**，为了保证模型间参数的同步，多设备间需要通讯，这是通过后端 (`Backend`)来完成的，通常情况下：**想使用GPU训练用`nccl`, 如果使用CPU用`gloo`。**

### DDP 数据并行


DDP在整个训练过程中始终在卡间维持着模型参数和优化器状态的<strong>同步一致性，</strong>其通过**Ring all-reduce algorithm**实现一致性。
- 所有的 gpu 连成一个 ring；
- 其同步过程，不需要等待所有的卡都计算完一轮梯度；
- 经过这个同步过程之后，所有的卡的 models/optimizers 就都会保持一致的状态；


![](/assets/A6z6b0QYcoXqTxxEi2DcxDd8nmc.png)

```Python
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data.distributed import DistributedSampler # 分布式采样

# 初始化进程组
dist.init_process_group(backend='nccl', init_method='env://')
model = DDP(model, device_ids=[local_rank], output_device=local_rank) 
# 模型广播，rank为当前进程的GPU编号

# 训练时需手动分配数据到当前GPU
inputs = inputs.to(rank)
outputs = model(inputs)
loss.backward()  # 梯度自动同步

# 或者自定义函数进行初始化包装
def init_process(rank_id, size, fn, backend='gloo'):
    """ Initialize the distributed environment. """
    os.environ['MASTER_ADDR'] = '127.0.0.1'
    os.environ['MASTER_PORT'] = '29500'
    dist.init_process_group(backend, rank=rank_id, world_size=size)
    fn(rank_id, size)
"""
支持多种后端（Backend）：
    gloo（CPU/GPU，适合小规模集群）
    nccl（NVIDIA GPU 专用，高性能）NVIDIA Collective Communication Library
    mpi（需要 MPI 环境，适合超级计算机）
node: 节点
rank/global_rank: 节点id
local_rank: 当前机器上的局部GPU编号
world_size: 总进程数
world_size = 节点数量 * 每个节点上Process数 = nnode * nproc_per_node
"""
# 释放进程
dist.destroy_process_group()
```

- 简单例子

```Python
import os, sys
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader

import torch.multiprocessing as mp
from torch.utils.data.distributed import DistributedSampler
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.distributed import init_process_group, destroy_process_group

def ddp_setup(rank, world_size):
    """
    Args:
        rank: Unique identifier of each process
        world_size: Total number of processes
    """
    # rank 0 process
    os.environ["MASTER_ADDR"] = "localhost"
    os.environ["MASTER_PORT"] = "12355"
    # nccl：NVIDIA Collective Communication Library 
    # 分布式情况下的，gpus 间通信
    init_process_group(backend="nccl", rank=rank, world_size=world_size)
    torch.cuda.set_device(rank)

class Trainer:
    def __init__(self, 
                 model: torch.nn.Module, 
                 train_dataloader: DataLoader, 
                 optimizer: torch.optim.Optimizer, 
                 gpu_id: int) -> None:
        self.gpu_id = gpu_id
        self.model = model.to(gpu_id)
        self.train_dataloader = train_dataloader
        self.optimizer = optimizer
        self.model = DDP(model, device_ids=[gpu_id])
    
    def _run_batch(self, xs, ys):
        self.optimizer.zero_grad()
        output = self.model(xs)
        loss = F.cross_entropy(output, ys)
        loss.backward()
        self.optimizer.step()
    
    def _run_epoch(self, epoch):
        batch_size = len(next(iter(self.train_dataloader))[0])
        print(f'[GPU: {self.gpu_id}] Epoch: {epoch} | Batchsize: {batch_size} | Steps: {len(self.train_dataloader)}')
        self.train_dataloader.sampler.set_epoch(epoch)
        for xs, ys in self.train_dataloader:
            xs = xs.to(self.gpu_id)
            ys = ys.to(self.gpu_id)
            self._run_batch(xs, ys)
    
    def train(self, max_epoch: int):
        for epoch in range(max_epoch):
            self._run_epoch(epoch)

# 示例数据
class MyTrainDataset(Dataset):
    def __init__(self, size):
        self.size = size
        self.data = [(torch.rand(20), torch.rand(1)) for _ in range(size)]

    def __len__(self):
        return self.size
    
    def __getitem__(self, index):
        return self.data[index]

def main(rank: int, world_size: int, max_epochs: int, batch_size: int):
    ddp_setup(rank, world_size)
    
    train_dataset = MyTrainDataset(2048)
    train_dataloader = DataLoader(train_dataset, 
                              batch_size=batch_size, 
                              pin_memory=True, 
                              shuffle=False, 
                              # batch input: split to each gpus (且没有任何 overlaping samples 各个 gpu 之间)
                              sampler=DistributedSampler(train_dataset))
    model = torch.nn.Linear(20, 1)
    optimzer = torch.optim.SGD(model.parameters(), lr=1e-3)
    
    trainer = Trainer(model=model, gpu_id=rank, optimizer=optimzer, train_dataloader=train_dataloader)
    trainer.train(max_epochs)
    # 释放进程
    destroy_process_group()

    
if __name__ == '__main__':
    
    import argparse
    parser = argparse.ArgumentParser(description='simple distributed training job')
    parser.add_argument('--max_epochs', type=int, help='Total epochs to train the model')
    parser.add_argument('--batch_size', default=32, type=int, help='Input batch size on each device (default: 32)')
    args = parser.parse_args()
    
    world_size = torch.cuda.device_count()
    # 使用torch.multiprocessing传入rank id
    mp.spawn(main, args=(world_size, args.max_epochs, args.batch_size), nprocs=world_size)

# 运行
# python ddp_gpus.py --max_epochs 5 --batch_size 32 
  
```

```Python
import os, sys
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader

import torch.multiprocessing as mp
from torch.utils.data.distributed import DistributedSampler
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.distributed import init_process_group, destroy_process_group

def ddp_setup():
    """
    Args:
        rank: Unique identifier of each process
        world_size: Total number of processes
    """
    # rank 0 process
#     os.environ["MASTER_ADDR"] = "localhost"
#     os.environ["MASTER_PORT"] = "12355"
    # nccl：NVIDIA Collective Communication Library 
    # 分布式情况下的，gpus 间通信
    init_process_group(backend="nccl")
    torch.cuda.set_device(int(os.environ['LOCAL_RANK']))
    # torhrun 无需设置rank worksize等，addr port backend实际使用可以由脚本进行输入
    
class Trainer:
    def __init__(self, 
                 model: torch.nn.Module, 
                 train_dataloader: DataLoader, 
                 optimizer: torch.optim.Optimizer, 
                 ) -> None:
        self.gpu_id = int(os.environ['LOCAL_RANK']) # 从环境获取local rank id
        self.model = model.to(self.gpu_id)
        self.train_dataloader = train_dataloader
        self.optimizer = optimizer
        self.model = DDP(model, device_ids=[self.gpu_id]) # 设置local rank id
        
    def _run_batch(self, xs, ys):
        self.optimizer.zero_grad()
        output = self.model(xs)
        loss = F.cross_entropy(output, ys)
        loss.backward()
        self.optimizer.step()
    
    def _run_epoch(self, epoch):
        batch_size = len(next(iter(self.train_dataloader))[0])
        print(f'[GPU: {self.gpu_id}] Epoch: {epoch} | Batchsize: {batch_size} | Steps: {len(self.train_dataloader)}')
        self.train_dataloader.sampler.set_epoch(epoch)
        for xs, ys in self.train_dataloader:
            xs = xs.to(self.gpu_id)
            ys = ys.to(self.gpu_id)
            self._run_batch(xs, ys)
    
    def train(self, max_epoch: int):
        for epoch in range(max_epoch):
            self._run_epoch(epoch)

class MyTrainDataset(Dataset):
    def __init__(self, size):
        self.size = size
        self.data = [(torch.rand(20), torch.rand(1)) for _ in range(size)]

    def __len__(self):
        return self.size
    
    def __getitem__(self, index):
        return self.data[index]

def main(max_epochs: int, batch_size: int):
    ddp_setup()
    
    train_dataset = MyTrainDataset(2048)
    train_dataloader = DataLoader(train_dataset, 
                              batch_size=batch_size, 
                              pin_memory=True, 
                              shuffle=False, 
                              # batch input: split to each gpus (且没有任何 overlaping samples 各个 gpu 之间)
                              sampler=DistributedSampler(train_dataset))
    model = torch.nn.Linear(20, 1)
    optimzer = torch.optim.SGD(model.parameters(), lr=1e-3)
    
    trainer = Trainer(model=model, optimizer=optimzer, train_dataloader=train_dataloader)
    trainer.train(max_epochs)
    # 释放进程
    destroy_process_group()

    
if __name__ == '__main__':
    
    import argparse
    parser = argparse.ArgumentParser(description='simple distributed training job')
    parser.add_argument('--max_epochs', type=int, help='Total epochs to train the model')
    parser.add_argument('--batch_size', default=32, type=int, help='Input batch size on each device (default: 32)')
    args = parser.parse_args()
    
#    world_size = torch.cuda.device_count()
    main(args.max_epochs, args.batch_size)
 
# torchrun --nproc-per-node=2 ddp_gpus_torchrun.py --max_epochs 5 --batch_size 32
# python -m torch.distributed.launch --use-env --nproc-per-node=2 ddp_gpus_torchrun.py --max_epochs 5 --batch_size 32
```

```Bash
# 通常采用启动方式
CUDA_VISIBLE_DEVICES="0,1" python -m torch.distributed.launch --nproc_per_node 2 ddp.py
"""
node：节点，可以是物理主机，也可以是容器；
rank和local_rank：都表示进程在整个分布式任务中的编号。
rank是进程在全局的编号，local_rank是进程在所在节点上的编号(当前机器上的局部GPU编号)。如果只有一个节点，那么二者是相等的。
在启动脚本中的--nproc_per_node即指定一个节点上有多少进程；
world_size：即整个分布式任务中进程的数量。
"""
```

```Bash
# 最新torch run 启动方式
torchrun --nproc_per_node=4 --nnodes=1 --node_rank=0 --rdzv_endpoint=localhost:1234 train.py

"""
torhrun 参数:
--nproc_per_node 每个节点使用的 GPU 数量。通常对应单机多卡训练。
--nnodes         使用的节点总数
--node_rank      当前节点的编号，从 0 开始。在单节点时为 0
--rdzv_endpoint  协调服务地址（rendezvous endpoint），用于节点间通信。
                 多节点训练时，所有节点都连接到这个地址进行协调。
--master_addr    主节点地址（IP 或 hostname），用于设置主节点位置，默认是localhost
--master_port    主节点端口，默认是29500
--use_env        不使用此标志时，torchrun 会自动设置环境变量（如RANK,WORLD_SIZE等）。
                 使用--use_env则需手动设置这些变量
--rdzv_backend   rendezvous后端类型，例如：c10d（默认）、etcd、zk等
--rdzv_id        分布式作业 ID，多个作业之间通过该 ID 区分，默认是随机生成
--standalone     表示以“单机模式”运行（不推荐与--rdzv_endpoint同时使用），
                 等价于--nnodes=1 --rdzv_endpoint=localhost:<port>
--max_restarts   最大重启次数（用于容错机制，默认为 0）
--monitor_interval 监控 worker 的时间间隔（单位秒）
--start_method   多进程启动方式，如spawn（默认）、fork、forkserver
--role           角色名称（用于多角色训练）
--no_python      如果你的训练脚本不是 Python 脚本，则加上这个选项（此时不会自动添加python前缀)
"""
```

### DDP 模型并行

#### TP，张量并行

[大规模训练之 transformer 中的张量模型并行](https://zhuanlan.zhihu.com/p/450689346)

1. FFN

![](/assets/RTK5bpxj0osbfJxiNR3cEkzRn3e.png)


$$A=\begin{bmatrix} A_1, A_2\end{bmatrix}$$

- ：按列分块（column-wise splits）

  - $A\in \mathbb R^{200\times 300}$
  - $A_i\in \mathbb R^{200\times 150}$

$$B=\begin{bmatrix} B_1\\B_2\end{bmatrix}$$

- ：按行分块（row-wise splits）

  - $B\in \mathbb R^{300\times 400}$
  - $B_j\in \mathbb R^{150\times 400}$
- $f(\cdot)$ 的操作是 element-wise 的，其实就是激活函数（比如 `tanh`）

  - $A$ 的列数 = $B$ 的行数
  - $A_i$ 的列数 = $B_j$ 的行数


![](/assets/DNCMbWxcaogM0BxXFmmcoP3sn4s.png)

$$\begin{split}f(X\cdot A)\cdot B&=f\left(X\begin{bmatrix}A_1,A_2\end{bmatrix}\right)\cdot\begin{bmatrix}B_1\\B_2\end{bmatrix}\\&=\begin{bmatrix}f(XA_1),f(XA_2)\end{bmatrix}\cdot\begin{bmatrix}B_1\\B_2\end{bmatrix}\\&=f(XA_1)\cdot B_1+f(XA_2)\cdot B_2\end{split}$$


1. Attention

![](/assets/QhOxbdcmuos44YxCBgIc0x0Unhh.png)

![](/assets/JgIlbI0JdoJXZRxu7yhcnnEcnhc.png)


#### 切分头并行 (Head Parallelism)
- 将 **多头注意力**中的$n_\text{heads}$按 GPU 数切分


![](/assets/WugqbnQ1NoBC9axKAbAcJEdxnFh.png)


## FSDP

### FSDP：Watchdog caught collective operation timeout

- 问题描述：训练时候训练一半，验证迭代hang住，程序超时抛出timeout，固定随机种子后，在相同Epoch，validation处稳定触发。
- 解决：参考>>[issue](https://github.com/pytorch/pytorch/issues/77562)

  - 基本上，训练代码中存在**只有在最新一个epoch的val损失达到新低时才会执行操作**，而代码中没有进行all_reduce同步不同rank的loss，使得不同的rank的损失结果可能不同，有的进入执行操作，有些跳过进入训练阶段，因此挂起。

  ```Python
  dist.all_reduce(loss, op=dist.ReduceOp.AVG) # 示例同步loss
  ```
