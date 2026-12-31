---
title: "Wandb"
order: 2
updated: 2025-09-20
---

[**weights&biases**](https://blog.csdn.net/shinuone/article/details/138538792)

- 若登陆(在线版本)，则在个人主页的Profle-Projects中保存实验记录，且每运行一次都将新增一条可视化数据，而不是只保留最近一次的运行结果。
- 若不登陆(离线版本)，无论是否登录，都将在当前路径下自动新建一个wandb文件夹，且每运行一次都将新增一个保存实验记录的文件夹。

```Bash
pip install wandb
```

1. 在线模式/未登录则离线模式

   ```Bash
   wandb login
   wandb login --relogin #用于更换账号
   ```
2. Python API

   ```Python
   wandb.init()          #初始化一个新的 wandb 实验，并开始记录实验的信息和结果。
   wandb.config.update() #更新实验的配置参数。
   wandb.log()           #记录实验指标和日志信息。
   wandb.finish()        #结束实验记录。
   
   wandb.save()          #保存实验结果和模型文件。
   wandb.restore         #从 wandb 云存储中恢复实验记录的模型参数或文件。
   
   wandb.watch()         #监视模型的梯度和参数。
   wandb.Api()           #访问 wandb 云服务的 API。
   wandb.Table()         #创建一个表格对象，用于显示数据。
   wandb.plot()          #创建并显示图表。
   wandb.Image()         #创建并显示图像。
   wandb.Video()         #创建并显示视频。
   wandb.Audio()         #创建并播放音频。
   
   wandb.init() 
   """#########################################################################
   函数功能：用于初始化一个新的 wandb 实验，并开始记录实验的信息和结果。
   函数说明：wandb.init(project=None, entity=None, group=None, job_type=None, config=None,
                      tags=None, resume=False, dir=None, name=None, notes=None, id=None,
                      magic=None, anonymous=None, allow_val_change=False, reinit=False, settings=None,)
   参数说明：
           project：实验所属的项目名称。
           entity：实验所属的实体（例如，团队或用户）。
           group：实验的分组名称。
           job_type：实验的类型（例如，训练、评估等）。
           config：实验的配置参数，可以是一个字典或 Namespace 对象。
           tags：实验的标签，可以是一个字符串列表。
           resume：如果为 True，则尝试恢复先前的实验。默认为 False。
           dir：存储实验数据和日志的目录路径。
           name：实验的名称。
           notes：实验的说明或注释。
           id：实验的唯一标识符。
           magic：用于指定特殊功能的魔法命令。
           anonymous：如果为 True，则匿名上传实验结果。默认为 False。
           allow_val_change：如果为 True，则允许修改已存在的配置参数。默认为 False。
           reinit：如果为 True，则重新初始化实验，忽略先前的配置。默认为 False。
           settings：一个字典，用于设置实验的其他参数。
   返回参数：
           一个 wandb.Run 对象，代表当前的实验运行。
   #########################################################################"""
   
   wandb.config.update() 
   """#########################################################################
   函数功能：用于更新当前实验的配置参数。 
   ———— 配置参数是在 wandb.init() 函数中指定的，并且可以在实验的整个运行过程中进行更新。
   函数说明：wandb.config.update(new_config=None, allow_val_change=None, **kwargs)
   参数说明：
           new_config：一个字典或 Namespace 对象，包含要更新的配置参数。
           allow_val_change：如果为 True，则允许修改已存在的配置参数。默认为 False。
           **kwargs：关键字参数，用于更新配置参数。
   #########################################################################"""
   
   wandb.log() 
   """#########################################################################
   函数功能：用于记录实验中的指标、损失、评估结果、日志信息等，并将它们保存到 Weights & Biases（wandb）平台上，以便后续分析和可视化。
   函数说明：wandb.log(data, step=None, commit=True, sync=True)
   参数说明：
           data：要记录的数据，可以是一个字典、列表、数字、字符串等。通常用于记录指标、损失等信息。
           step：可选参数，表示记录的步骤或轮数。如果不提供，则默认为当前步骤或轮数。
           commit：可选参数，表示是否立即提交记录。默认为 True，表示立即提交。
           sync：可选参数，表示是否同步记录到云端。默认为 True，表示同步记录。
   #########################################################################"""
   
   wandb.finish()
   """#########################################################################
   函数功能：用于结束当前的实验记录，并将记录的数据保存到 wandb平台上。
   函数说明：wandb.finish(exit_code: Optional[int] = None, quiet: Optional[bool] = None)
   参数说明：
           exit_code        设置为 0 以外的值将运行标记为失败
           quiet            设置为 true 以最小化日志输出
   #########################################################################"""
   ```
3. Example

   ```Python
   import wandb
   import random
   
   # 🐝 1️⃣ Start a new run to track this script
   wandb.init(
       # Set the project where this run will be logged
       project="basic-intro",
       # We pass a run name (otherwise it’ll be randomly assigned, like sunshine-lollypop-10)
       name=f"experiment",
       # Track hyperparameters and run metadata
       config={
           "learning_rate": 0.02,
           "architecture": "CNN",
           "dataset": "CIFAR-100",
           "epochs": 10,
       })
   
   # This simple block simulates a training loop logging metrics
   epochs = 10
   offset = random.random() / 5
   for epoch in range(2, epochs):
       acc = 1 - 2 ** -epoch - random.random() / epoch - offset
       loss = 2 ** -epoch + random.random() / epoch + offset
   
       # 🐝 2️⃣ Log metrics from your script to W&B
       wandb.log({"acc": acc, "loss": loss})
   
   # Mark the run as finished
   wandb.finish()
   
   ```
