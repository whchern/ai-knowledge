---
title: "数据"
lastUpdated: "2025-12-21"
---

通常获取到的原始数据是int8，范围为[0，255]（图像传感器（摄像头、手机、相机）输出的是 8-bit 数字信号）

```Bash
原始图像 (H, W, 3) uint8 [0,255]
       ↓
img = img.astype(np.float32) / 255.0     # → [0,1]
       ↓
img = cv2.resize(img, (224, 224))        # 空间缩放
       ↓
img = (img - IMAGENET_MEAN) / IMAGENET_STD  # 标准化到 ~[-2, 2]
       ↓
输入模型
```
