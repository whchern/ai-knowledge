---
title: "进程，线程，协程"
lastUpdated: "2025-12-09"
---

参考：https://space.bilibili.com/59807853/lists/899404?type=season

## 总起

1. 进程 (Process)

<strong>核心定义：</strong>进程是**操作系统进行资源分配和调度的基本单位**。

**详细说明：**

- **资源的容器**：当一个程序（如Chrome浏览器）启动时，操作系统会为它创建一个进程，并分配独立的资源包。这个资源包包括：

  - **内存空间**：拥有自己独立的虚拟地址空间（代码段、数据段、堆、栈）。
  - **系统资源**：如文件句柄、网络端口、设备句柄等。
- **隔离性**：进程之间是相互隔离的。一个进程崩溃通常不会影响其他进程（例如，Word崩溃了不会导致Excel也跟着崩溃）。这种隔离是通过硬件和操作系统机制实现的，保证了安全性和稳定性。
- **heavyweight (重量级)**：创建、销毁和切换进程的开销很大，因为需要分配和回收大量资源，以及保存和恢复整个CPU上下文（寄存器、内存映射等）。

**比喻：**

> 进程就像一个**独立的办公室**。每个办公室有自己独立的房间（内存空间）、电话线（系统资源）、办公设备。办公室之间互不干扰，沟通需要走正式的流程（进程间通信，IPC），比如发邮件或开会，成本较高。

---

1. 线程 (Thread)

<strong>核心定义：</strong>线程是**进程中的一条执行流**，是**CPU调度和执行的最小单位（CPU核心直接调度和执行的基本单位是线程）。一个进程可以包含多个线程。**

**详细说明：**

- **共享资源**：同一进程下的所有线程**共享进程的内存空间和系统资源**（如全局变量、堆空间、打开的文件）。这使得线程间通信非常高效，可以直接读写共享数据。
- **私有资源**：每个线程有自己独立的**线程上下文**（如程序计数器、寄存器集合、栈空间）。栈用于存储局部变量和函数调用链。
- **lightweight (轻量级)**：创建、销毁和切换线程的开销远小于进程，因为它们不需要创建新的资源容器，只需要管理自己的执行上下文。
- **并发与同步问题**：由于共享内存，多线程编程必须谨慎处理**竞态条件**和**数据不一致**问题，需要使用<strong>锁（Lock）、信号量（Semaphore）</strong>等同步机制来确保线程安全，这使得编程模型更复杂。

**比喻：**

> 线程就像同一个办公室里的**多个员工**。他们共享办公室的所有资源（打印机、冰箱、公共区域），但每个人都有自己独立的任务列表（程序计数器）和办公桌抽屉（栈）。他们沟通非常方便，转头说句话就行（共享内存），但也可能因此互相干扰（一个员工把打印机弄卡纸了，所有人都用不了），所以需要一些规则来协调（同步机制）。

---

1. 协程 (Coroutine)

<strong>核心定义：</strong>协程是一种**用户态的、更轻量级的线程**，也常被称为“微线程”。它的调度完全由用户程序控制，而不是由操作系统内核调度。

**详细说明：**

- **用户态调度**：协程的创建、切换和销毁都在用户态完成，**不涉及操作系统内核**。避免了线程切换时巨大的“模式切换”（从用户态切换到内核态，再切回来）开销。
- **协作式调度**：协程是“协作式”的。一个协程必须<strong>主动让出（yield）</strong>执行权，另一个协程才能开始执行。这与线程的“抢占式”调度（由操作系统强制分配时间片）不同。这意味着一个协程如果不让出CPU，可能会“饿死”其他协程。
- **极高的并发性**：因为极其轻量，你可以轻松创建数万甚至数十万个协程，而线程通常最多只能创建几千个。
- **适用于I/O密集型任务**：协程的优势在于处理大量I/O操作（网络请求、文件读写）。当一个协程遇到I/O阻塞时，它可以主动让出CPU，让其他协程运行，等I/O数据就绪后再回来继续执行。这样，CPU在等待I/O时就不会空闲，极大地提高了效率。

**比喻：**

> 协程就像**一个员工同时处理多项任务**的能力。他正在写报告（协程A），突然需要等一个邮件回复（I/O阻塞），他不需要傻等，而是把报告暂时放到一边（yield），立刻去画图表（协程B）。等邮件来了（I/O就绪），他再放下图表，继续写报告。这个“切换”完全由员工自己决定，效率极高，但前提是员工必须自觉（协作式）。

---

1. 异步 (Asynchronous)

<strong>核心定义：</strong>异步是一种**编程范式**，它允许一个操作“在未来某个时间点完成”，而**不阻塞**当前的执行流。

**详细说明：**

- **非阻塞**：调用一个异步函数（如`async_read_file`）时，它会立即返回一个“未来值”或“承诺”（例如Python的`Future`，JavaScript的`Promise`），而不会等待实际的文件读取完成。程序可以继续执行后面的代码。
- **回调与事件循环**：异步编程通常依赖于一个**事件循环 (Event Loop)**。事件循环不断地检查哪些异步操作已经完成了（例如，文件读完了，网络请求返回了），然后调用事先注册好的<strong>回调函数 (Callback)</strong>来处理结果。
- **与协程的关系**：**协程是实现异步编程的完美工具**。`async/await`语法糖是现代语言（如Python, JavaScript, Go）管理协程和异步流程的常用方式，它让异步代码写起来像同步代码一样直观，避免了“回调地狱”。

  - `async`：声明一个函数是异步的。
  - `await`：用在异步操作前，表示“等待这个异步操作完成，但在等待期间，当前协程让出CPU，事件循环可以去执行其他协程”。

**比喻：**

> 异步就像**点餐后拿号**。你点完餐（发起异步请求），拿到一个号码（Future/Promise），你不需要在柜台前傻等（阻塞），可以去干别的，比如玩手机（执行其他任务）。当你的餐做好了（操作完成），广播会叫你（事件循环调用回调），你再去取。

---

1. 总结与关系

| 特性 | 进程 | 线程 | 协程 |
|-|-|-|-|
| **调度者** | 操作系统内核 | 操作系统内核 | 用户程序/事件循环 |
| **资源占用** | 多（独立内存） | 中（共享内存） | 极少（只需栈上下文） |
| **切换开销** | 高（内核态） | 中（内核态） | 极低（用户态） |
| **数据共享** | 困难（需要IPC） | 容易（共享内存） | 极其容易（共享内存） |
| **并发数量** | 少（几十上百个） | 中（几百上千个） | 极多（数万甚至百万） |
| **编程难度** | 中 | 高（需复杂同步） | 中（逻辑清晰） |
| **可靠性** | 高（相互隔离） | 低（一崩全崩） | 低（一崩全崩） |

**它们如何协同工作：**

现代高性能服务器（如Nginx, Tornado）的典型架构是：

**多进程（利用多核CPU） + 多线程（管理连接或计算） + 协程（处理海量I/O） + 异步（编程模型）**。

1. 启动多个**进程**（Worker Processes），绑定到不同的CPU核心上，充分利用多核。
2. 每个**进程**内运行一个**事件循环**。
3. 每个事件循环上管理着成千上万个**协程**。
4. 每个**协程**处理一个网络连接或一个业务逻辑单元。
5. 当协程遇到I/O操作时，使用**异步**调用，主动让出CPU，事件循环会调度其他就绪的协程运行。


## 多线程

- 线程（thread）是操作系统中能够进行运算的最小单位，包含于进程之中，一个进程可以有多个线程，这意味着一个进程中可以并发多个线程，即为多线程。

  - threading模块使用**共享内存**来实现多线程，所有线程都共享一样的变量。
  - threading更常使用于I/O密集型任务
  - 线程周期：新建——就绪——运行——阻塞——死亡。
  - 主线程与子线程：多线程实际上指的就是只在主线程中运行多个子线程。所有子线程和主线程都同属于一个进程。

  ```Python
  import threading
  from threading import Thread
  
  # Newthread = Thread(target=function, args=(argument1,argument2,...), name=name)
  # Newthread: 创建的线程对象
  # function: 要执行的函数
  # argument1,argument2: 传递给线程函数的参数，为tuple类型
  # name: 线程名
  # daemon：default False, 默认前台线程
  # Newthread.start() # 开始线程
  # Newthread.join() # 阻塞线程，主线程会等待该线程结束
  # join方法可以用于阻塞主线程的顺序执行，因此，在主线程中使用可以调整各个子线程的执行顺序
  
  from threading import Thread
  import time
  from time import sleep
   
  # 自定义的函数，可以替换成其他任何函数
  def task(threadName, number, letter):
      print(f"【线程开始】{threadName}")
      m = 0
      while m < number:
          sleep(1)
          m += 1
          current_time = time.strftime('%H:%M:%S', time.localtime())
          print(f"[{current_time}] {threadName} 输出 {letter}")
      print(f"【线程结束】{threadName}")
   
   
  thread1 = Thread(target=task, args=("thread_1", 6, "a"))  # 线程1：假设任务为打印6个a
  thread2 = Thread(target=task, args=("thread_2", 4, "b"))  # 线程2：假设任务为打印4个b
  thread3 = Thread(target=task, args=("thread_3", 2, "c"))  # 线程3：假设任务为打印2个c
   
  thread1.start()  # 线程1启动
  thread2.start()  # 任务2启动
  thread2.join()   # 等待线程2
  thread3.start()  # 线程2完成任务后线程3才启动
  thread1.join()   # 等待线程1完成线程
  thread3.join()   # 等待线程3完成线程
  
  # 打印线程
  for thread in threading.enumerate():
      print(f"Thread Name: {thread.name}, Thread ID: {thread.ident}")
  ```
- 前台线程/后台线程

  - threading.Thread的`daemon`参数控制：

  1. `False`：前台线程，当所有的前台线程都执行完毕时，整个程序才退出。
  2. `True`：后台线程，主进程结束时，所有未执行完成的后台线程也都会直接自动结束。
- 线程同步（线程锁）锁提供如下方法：

  - 由于threading模块的中线程的变量和数据结构共享，可能会出现多个线程同时修改一个数据的情况。当某个线程访问数据时，需要先对其加锁，其他线程若再想访问这个数据就会被阻塞，直到前一个线程解锁释放。
  - `Lock`（互斥锁）：基本的锁类型，同一时间只能被一个线程获取，如果锁已经被某个线程持有，其他尝试获取该锁的线程会被阻塞，直到锁被释放。
  - `RLock`（可重入锁）：允许同一个线程多次获取同一个锁而不会导致死锁，内部维护了一个计数器和一个所有者线程标识。

  1. Lock.acquire([blocking])
  2. Lock.release()
  3. threading.Lock() 加载线程的锁对象，是一个基本的锁对象，一次只能一个锁定，其余锁请求，需等待锁释放后才能获取
  4. threading.RLock() 多重锁，在同一线程中可用被多次acquire。如果使用RLock，那么acquire和release必须成对出现，调用了n次acquire锁请求，则必须调用n次的release才能在线程中释放锁对象

  ```Python
  import threading
  from threading import Lock
  Lock = threading.Lock()  # 在threading模块中获得锁类
  Lock.acquire()  # 设置锁
  print(data)
  Lock.release()  # 释放锁
  
  wiht Lock():
      print(data)
      
  # example
  #coding=utf8
  import threading
  import time
  
  num = 0
  def sum_num(i):
      lock.acquire()
      global num
      time.sleep(1)
      num +=i
      print num
      lock.release()
      # RLock 可用：
      # lock.acquire()
      # global num
      # lock.acquire() # lock 会阻塞在这里
      # time.sleep(1)
      # num +=i
      # lock.release()
      # print num
      # lock.release()
  
  print '%s thread start!'%(time.ctime())
  
  try:
     lock=threading.Lock()
     list = []
     for i in range(6):
         t =threading.Thread(target=sum_num,args=(i,))
         list.append(t)
         t.start()
     for threadinglist in list:
          threadinglist.join()
  
  except KeyboardInterrupt,e:
      print "you stop the threading"
  
  print '%s thread end!'%(time.ctime()) 
  ```

另有RLock锁，详情参考：

https://blog.csdn.net/brucewong0516/article/details/81050939

[python多线程中Lock()与RLock()锁](https://blog.csdn.net/comprel/article/details/72798354?utm_medium=distribute.pc_relevant.none-task-blog-2~default~baidujs_baidulandingword~default-0-72798354-blog-81050939.235^v43^pc_blog_bottom_relevance_base7&spm=1001.2101.3001.4242.1&utm_relevant_index=3)

## 多进程

- python中的GIL锁的存在，**Python解释器只允许一个Python进程使用**，这意味着对于一个解释器只允许一个进程在运行，这也是为什么threading模块无法适用于CPU密集型这类需要大量CPU资源的任务，因为一个进程的CPU资源有限，无论开启多少个线程，总的资源就只有那些，总耗时不会有太大变化。而multiprocessing模块则可以开多个进程，能够更快速的处理CPU密集型任务。

  - multiprocessing基于子进程，每个子进程之间都有独立的变量和数据结构。
  - multiprocessing模块更适用于包含较多计算的CPU密集型任务（矩阵运算，图片处理类任务）。

```Python
import multiprocessing
```

## 异步
