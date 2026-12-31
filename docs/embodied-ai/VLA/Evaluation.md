---
title: "Evaluation"
order: 3
updated: 2025-09-21
---

## VLA benchmark 常见的数据格式

VLA 的任务一般是：输入视觉 + 文本指令 → 输出动作／行为。为了测评，这里需要给出一组“样本 episodes（或 scenes / tasks）”，包含观测、指令、以及理想／真实的动作序列。通用的数据格式会包括：

| **字段** | **含义** | **举例** |
|-|-|-|
| **instruction** | 自然语言指令／任务描述 | “Pick up the red block and place it on the green platform.” |
| **visual observation(s)** | 图像／视频帧／深度图／点云等 | RGB 图像，可能多个 time‐step；或全景图 / 多视角图像等 |
| **state /**  <br/> **environment context** | 状态信息，包括机器人自身的状态、物体的位姿、环境几何／语义等 | 机器臂关节角度；抓手状态；车辆速度／位置；物体类别位置 etc. |
| **action(s)** | 要预测／执行的动作或动作序列 | 移动向量 Δx, Δy, Δz + 抓手开合；或者离散动作（“reach”, “grasp”, “move to target”）等 |
| **episode / task identifier** | 区分任务／场景的 ID | 如 “task‐001”, “scene‐23” |
| **ground truth / label** | “正确”的动作或成功标准 | 动作序列 / 成功与否 flag；作业是否被正确执行 |
| 环境设置 /变体（可选） | 用来测试泛化／鲁棒性的变体：光照、相机视角、加入干扰物、unseen objects 等 | “lighting = low”, “camera_pose = side view”, etc. |
| 额外的 metadata | 时间步长 /频率（action frequency, frame rate）、动作空间是连续还是离散、任务是否分子步骤、是否有子目标等。 |  |

---

## VLA benchmark 的测评流程（evaluation pipeline）

一般流程如下：

1. **数据准备 / 任务／场景设计**

   - 定义一组任务 /类别（例如 pick‐and‐place, tool use, navigation, opening drawers 等）。
   - 准备场景 (环境)：对象、布局、可能的扰动（干扰物 /遮挡 /不同光照 /相机角度等）。
   - 将任务指令写成自然语言，有时含有多种表达或重述，以测试语言鲁棒性。
2. **模型输入**

   - 给模型提供指令 + 初始视觉观测 + 环境状态（如果有）。
   - 有的 benchmark 是一步动作预测；有的要预测整个动作序列或轨迹。
3. **动作生成 /执行**

   - 模型输出动作 → 在仿真或真实环境中执行这些动作序列。
   - 动作可以离散或连续；如果是连续可能还要插值／解码。
4. **任务／episode 结束评估**

   - 完成某条件或达到终止条件（例如到目标位置、完成搬运、失败超时等）。
   - 在整个 episode 中度量动作、时间、路径等。
5. **统计指标计算**

   - 对所有测试样本，计算成功率 (Success Rate)／子目标完成率／路径效率等指标。
   - 有的测试多种变体（lighting, camera view, unseen objects 等），统计这些变体下的性能差异以评估鲁棒性。
   - 通常做可视化／误差分析／显著性度量。

---

## 常用测评指标（evaluation metrics）

| **指标名称** | **含义 / 测评内容** | **优点 & 限制** |
|-|-|-|
| **Success Rate (SR)** | 最终任务是否成功完成的比例 | 直观，但不能评估效率或质量；两个成功任务中一个用了很长时间也算成功。 |
| **Subgoal /**   <br/>**Goal Condition Success** | 如果任务有多个子步骤 → 每个子步骤达成率；或者中间状态是否满足要求 | 更细粒度的信息；能分析哪一步出错；但子任务常要人工定义。 |
| **Efficiency / Path‐length / Action‐count / Time** | 完成任务所需动作数 /路径长度 /时间／步骤数 | 衡量行为效率；避免无谓动作。 |
| **SPL (Success weighted by Path Length)** | 在导航等任务中：成功与否还要看路径是否接近最优或短路径。 | 将效率和成功结合。但对非导航任务不一定适用。 |
| **Robustness指标** | 在 lighting, camera pose,干扰物, unseen objects, instruction paraphrase 等变体下的性能差异 | 测模型泛化和现实适应性，很重要。 |
| **Localization / Perception准确性** | 模型是否识别正确目标物体、位置是否准确；例如 vision 模块是否能正确识别语义 or spatial关系 | 判断错误来自视觉还是控制。 |
| **Action / Motion误差** | 动作输出与 ground truth 的差距（例如角度误差，抓取位置误差） | 对连续动作非常重要；看动作质量。 |
| **Language／Instruction理解准确性** | 如果有 QA 或 multiple choice 或 instruction paraphrase，评模型理解指令的能力 | 区分“明白任务”和“能执行任务”。 |

---

## 纯数据集评估

### 难点

- 没有环境反馈，没有动作‐影响可观测（比如动作执行后的状态），所以不能“观察”模型是否成功将物体移到目标位置。
- 动作输出可能是连续控制指令／运动轨迹，但没有真实物理环境去执行，也许 ground truth 给了一个动作序列，但该动作是否在环境中可执行或有没有碰撞等信息是缺失的。
- 真实的任务完成一般需要视觉 + 动作 + 环境状态的交互。但在纯数据集里常常只能获得视觉 +语言 + ground truth 动作标签／轨迹。

---

### 纯数据集评价方式 /指标

1. **动作／轨迹误差 (Action / Trajectory Error)**

   - 比较模型输出动作（或整个动作序列／轨迹）与 ground truth 的误差，比如 MSE（Mean Squared Error）、MAE（Mean Absolute Error），或 L2 距离。
   - 如果是离散动作序列，则可能是分类精度（正确离散动作标签的比例）。
2. **完成 /目标状态近似 (Completion Rate via final state / terminal action)**

   - 虽然没有实际执行环境，但 ground truth 通常包含某个最终目标状态（如果是轨迹的话），或者至少最后一个动作／状态。可以判断模型预测的最后一个动作／状态是否接近 ground truth 或满足某个条件。
   - 例如，在 “offline robotics / manipulation trajectories” 数据集里，如果最后一个动作是抓取、放置等，用预测的最后动作和真实最后动作作比较，看是否一致。
3. **归一化误差 /标准化误差 (Normalized Error Metrics)**

   - 为了让不同任务、不同数据尺度之间可比，常用归一化误差，比如将误差除以轨迹总长度、最大动作幅度，或是预设最大可能误差。
   - 比如 OpenX_embodiment benchmark 中就用 NAMSE（Normalized Average MSE）等指标。 ([Preprints](https://www.preprints.org/frontend/manuscript/ca2e626fe4a043c515eabf71bc9d685e/download_pub?utm_source=chatgpt.com))
4. **分类精度 /离散动作准确率 (Accuracy of discrete action prediction)**

   - 如果动作是从一个离散集合（e.g. “turn left”, “go forward”, “stop”）中选择，那么可以用准确率 (#predict == ground truth) / total。
   - 有些还使用 Top‐k 准确率（如果允许多个可能标签）。
5. **任务类别 /情境／问答评价方式 (Task‐rooted Q&A or human judgement)**

   - 有些 datasets，会把动作预测任务转换成问答或判断式任务。例如，“看图 + 指令 → 这个动作是不是正确？”，让人类标注或 crowdsource 评价模型输出是否合理；或者与 ground truth做对比给分。
   - 有时用参考答案 + 自动评估（例如将模型预测的动作序列映射成一个文本描述／分类标签，再与 ground truth 文本或标签比较）。
6. **关联指标 /辅助指标 (Auxiliary / Proxy Metrics)**

   - 视觉／语言理解指标，比如识别物体／定位准确度，语义关系理解是否正确（object bounding box, segmentation etc.）。这些反映模型是否对环境“看懂”。
   - 有时语言指令理解度指标：指令中提到的关键对象／属性是否被模型正确地在动作中体现。
7. 纯数据集里“任务成功”的判断标准（常用约定）在有 ground truth 动作或轨迹的 offline 数据集里，经常会约定以下方法来判断“任务成功”或“goal‐completion”：

   - 看最终预测动作是不是与 ground truth 最后的动作相同／非常接近。例如是否将某物体放在正确位置等。
   - 看预测动作序列在某个时间步是否与 ground truth 能够到达目标状态（如物体位置、抓取状态等）——即使中间可能偏差，只要终点接近即可被视为成功。
   - 设置一个容忍阈值 (“tolerance”)：比如如果最终放置位置与目标位置的距离在某个阈值以内，就认为成功。这个阈值由数据集标注者或任务设计者设定。
   - 离散标签任务里，如果动作标签是“正确放置”、“抓取物体”、“关闭门”等，预测对了标签就成功。

---

### OpenX Embodiment / DriveAction 中的具体做法

- 在 *“Benchmarking Vision, Language, & Action Models on Robotic Learning Tasks”*（OpenX 数据集集合）里：

  - 使用 **AMSE (Average MSE)**：所有轨迹中模型的动作预测与 ground truth 动作之间的均方误差。 
  - 使用 **NAMSE (Normalized AMSE)**：将误差标准化以适应尺度差异。
  - 使用 **Completion Rate**：通过模型预测的 “最终动作” 与 ground truth 的 “最终动作” 一致性来估计任务达成率。虽然没有仿真环境去执行整个动作去验证状态变化。
- 在 *DriveAction* 这个benchmark里：

  - 数据是从真实驾驶场景收集的，有用户实际操作的动作标签（离散动作）。
  - 模型预测这些离散动作的准确率（预测动作标签与真实驾驶者标签一致性）。这是一个“直接的”指标。 
  - 还做 ablation：缺少视觉／语言 input 情况下准确率下降量，以评估视觉 vs语言 在预测动作中贡献多少。 

```Python
import numpy as np

# 假设有函数 load_episode() 返回 observations, ground_truth_actions, metadata, etc.
episodes = load_all_episodes(data_path)

def compute_mse(gt_actions, pred_actions):
    # gt_actions and pred_actions 是 shape [T, action_dim]
    return np.mean((gt_actions - pred_actions)**2)

def compute_final_action_accuracy(gt_actions, pred_actions, tolerance=1e-3):
    # 看最后一个动作和 GT 最后一个动作是否接近
    final_gt = gt_actions[-1]
    final_pred = pred_actions[-1]
    return np.all(np.abs(final_gt - final_pred) <= tolerance)

def normalized_mse(gt_actions, pred_actions):
    # 也许 normalize by range of actions or by max magnitude
    max_range = np.max(np.abs(gt_actions))  # 或者预设值
    return np.mean(((gt_actions - pred_actions) / (max_range + 1e-8))**2)

# 主评估 loop
all_mse = []
all_norm_mse = []
all_final_acc = []
for ep in episodes:
    gt = ep['actions']
    pred = model.predict(ep['observations'], ep['task'])
    mse = compute_mse(gt, pred)
    norm_mse = normalized_mse(gt, pred)
    final_acc = compute_final_action_accuracy(gt, pred, tolerance=0.01)
    all_mse.append(mse)
    all_norm_mse.append(norm_mse)
    all_final_acc.append(final_acc)

print("Mean MSE:", np.mean(all_mse))
print("Mean Normalized MSE:", np.mean(all_norm_mse))
print("Final Action Accuracy:", np.mean(all_final_acc))
```
