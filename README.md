# YOLOv8 校园交通检测与计数

基于 YOLOv8 的校园交通目标检测与计数系统。

## 环境配置

### 1. 安装依赖

```bash
pip install -r requirements.txt
```

### 2. 准备数据集

将数据集上传到服务器后，确保目录结构如下：

```
datasets/
├── images/
│   ├── train/
│   └── val/
└── labels/
    ├── train/
    └── val/
```

### 3. 配置文件

检查 `configs/datasets.yaml` 配置是否正确。

## 训练模型

```bash
cd src
python train.py
```

训练参数在 `train.py` 中可调整：
- epochs: 训练轮数（默认100）
- batch: 批次大小（默认48）
- imgsz: 图像尺寸（默认640）

## 预测

```bash
cd src
python predit.py
```

训练完成后，模型权重保存在 `runs/detect/train/weights/best.pt`
