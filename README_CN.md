# YOLO Vision Industry Base

> **YOLOv8 / YOLO11 统一训练与部署模板**
> 训练 → 验证 → 导出 → 部署（ONNX / TensorRT C++）→ 性能测速

[![Python](https://img.shields.io/badge/Python-3.10+-blue.svg)](https://www.python.org/)
[![Ultralytics](https://img.shields.io/badge/Ultralytics-YOLOv8%2FYOLO11-blueviolet)](https://github.com/ultralytics/ultralytics)
[![TensorRT](https://img.shields.io/badge/TensorRT-8.6+-green.svg)](https://developer.nvidia.com/tensorrt)
[![License](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

---

## 功能亮点

- **统一训练** — `scripts/train.py`，YAML 驱动配置：模型 / 优化器 / 数据增强 / 日志。
- **验证评估** — `scripts/val.py`，输出 mAP@50 / 75 / 50-95，每类 AP，推理速度。
- **多模式推理** — `scripts/predict.py`，支持图片 / 视频 / 摄像头 / 文件夹批量。
- **多格式导出** — `scripts/export.py` → ONNX / TensorRT / OpenVINO / CoreML / TFLite。
- **TensorRT C++ 推理引擎** — 完整的前后处理 + NMS + 交互式 CLI。
- **性能测试** — `scripts/benchmark.py` 测量 PyTorch / ONNX / TensorRT 的 FPS 与延迟。
- **COCO 指标** — 内置 mAP 计算 + pycocotools 集成。
- **可视化工具** — `utils/visualize.py`：绘制检测框、混淆矩阵、结果拼接。
- **零私有逻辑** — 通用模板，可直接 Fork 到任何 CV 项目，可直接开源到 GitHub。

---

## 项目结构

```
yolo-vision-industry-base/
├── configs/
│   ├── dataset.yaml          # 数据集路径 & 类别定义
│   ├── train_config.yaml     # 训练超参数
│   └── export_config.yaml    # 导出配置
├── data/
│   ├── images/
│   │   ├── train/            # 训练图片
│   │   └── val/              # 验证图片
│   └── labels/
│       ├── train/            # YOLO 格式 .txt 标签
│       └── val/
├── scripts/
│   ├── train.py              # 训练入口
│   ├── val.py                # 验证评估
│   ├── predict.py            # 推理（图片/视频/摄像头）
│   ├── export.py             # 模型导出（ONNX / TRT 等）
│   └── benchmark.py          # FPS & 延迟基准测试
├── tensorrt/
│   ├── CMakeLists.txt        # C++ 构建配置
│   ├── include/
│   │   └── yolov8_trt.h      # TensorRT 引擎头文件
│   ├── src/
│   │   └── yolov8_trt.cpp    # 引擎实现
│   └── main.cpp              # CLI 推理演示
├── utils/
│   ├── dataset.py            # 自定义 YOLO 数据加载器
│   ├── metrics.py            # mAP & COCO 评估
│   └── visualize.py          # 绘图 & 可视化工具
├── tests/
│   └── test_export.py        # 配置 & 工具函数测试
├── requirements.txt
├── .gitignore
├── README.md
└── README_CN.md
```

---

## 快速开始

### 1. 安装依赖

```bash
# 创建虚拟环境 (Python 3.10+)
python -m venv venv && source venv/bin/activate   # Linux/Mac
# python -m venv venv && venv\Scripts\activate    # Windows

# 安装 PyTorch（根据 CUDA 版本选择）
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121

# 安装项目依赖
pip install -r requirements.txt
```

### 2. 准备数据集

按 **YOLO 格式**组织数据：

```
data/
├── images/
│   ├── train/000001.jpg
│   └── val/000002.jpg
└── labels/
    ├── train/000001.txt    # class xc yc w h (归一化)
    └── val/000002.txt
```

编辑 `configs/dataset.yaml` — 设置 `path`、`nc` 和 `names`。

> **COCO 示例：** 从 [Ultralytics assets](https://github.com/ultralytics/assets/releases) 下载 COCO128 并解压到 `data/` 目录。

### 3. 训练

```bash
# 基础训练
python scripts/train.py --config configs/train_config.yaml

# 命令行覆盖参数
python scripts/train.py \
    --model yolov8s.pt \
    --epochs 100 \
    --batch 32 \
    --imgsz 640 \
    --device 0

# 选择模型版本
python scripts/train.py --model yolov8n.pt   # nano
python scripts/train.py --model yolov8s.pt   # small
python scripts/train.py --model yolov8m.pt   # medium
python scripts/train.py --model yolov8l.pt   # large
python scripts/train.py --model yolov11n.pt  # YOLO11 nano
```

### 4. 验证

```bash
python scripts/val.py \
    --weights runs/train/weights/best.pt \
    --data configs/dataset.yaml \
    --batch 16 \
    --save-json
```

### 5. 推理

```bash
# 单张图片
python scripts/predict.py test.jpg --weights runs/train/weights/best.pt

# 视频文件
python scripts/predict.py input.mp4 --weights runs/train/weights/best.pt

# 摄像头（默认）
python scripts/predict.py

# 文件夹批量
python scripts/predict.py /path/to/images/ --weights runs/train/weights/best.pt
```

### 6. 导出模型

```bash
# ONNX (动态 batch, FP32)
python scripts/export.py --weights runs/train/weights/best.pt --format onnx

# ONNX + FP16
python scripts/export.py --weights runs/train/weights/best.pt --format onnx --half

# TensorRT 引擎
python scripts/export.py --weights runs/train/weights/best.pt --format engine --half

# 全部格式
python scripts/export.py --weights runs/train/weights/best.pt --all-formats
```

### 7. 性能测速

```bash
# PyTorch
python scripts/benchmark.py --model runs/train/weights/best.pt

# ONNX Runtime
python scripts/benchmark.py --model runs/train/weights/best.onnx

# 保存结果
python scripts/benchmark.py --model runs/train/weights/best.pt --output results.json
```

---

## TensorRT C++ 部署

### 环境要求

- **CUDA** 11.8+ & cuDNN 8.9+
- **TensorRT** 8.6+ ([下载](https://developer.nvidia.com/tensorrt))
- **OpenCV** 4.x
- **CMake** 3.18+

### 编译

```bash
cd tensorrt/
mkdir build && cd build
cmake .. -DTensorRT_ROOT=/path/to/TensorRT-8.6.1.6
make -j$(nproc)
```

### 使用

```bash
# 图片推理
./yolo_trt_infer --engine model.engine --image test.jpg --output result.jpg

# 视频推理
./yolo_trt_infer --engine model.engine --video input.mp4

# 性能基准测试
./yolo_trt_infer --engine model.engine --benchmark --iterations 500

# 自定义阈值
./yolo_trt_infer --engine model.engine --image test.jpg --conf 0.4 --iou 0.5
```

### 引擎处理流程

- **预处理：** letterbox 等比缩放 → BGR→RGB → 归一化 [0,1] → CHW 排列。
- **推理：** TensorRT enqueueV3 + CUDA stream 异步执行。
- **后处理：** 解码 YOLOv8 输出张量 → 置信度阈值过滤 → NMS 去重。
- 支持动态 batch（导出 ONNX 时加 `--dynamic`）。

---

## 配置参考

### `configs/dataset.yaml`

| 键      | 说明                       |
|---------|----------------------------|
| `path`  | 数据集根目录（相对/绝对）  |
| `train` | 训练图子目录               |
| `val`   | 验证图子目录               |
| `nc`    | 类别数量                   |
| `names` | 字典 `{类别ID: "名称"}`    |

### `configs/train_config.yaml`

| 区块         | 关键参数                                                   |
|--------------|------------------------------------------------------------|
| `model`      | `name` (预训练权重), `nc`                                  |
| `train`      | `epochs`, `batch`, `imgsz`, `workers`, `device`           |
| `optimizer`  | `type`, `lr0`, `lrf`, `momentum`, `weight_decay`          |
| `augment`    | `mosaic`, `mixup`, `hsv_*`, `flip*`, `scale`, `translate` |
| `log`        | `project`, `name`, `save_period`, `save_dir`               |

### 参数优先级

CLI 参数 > YAML 配置文件 > Ultralytics 默认值

---

## 测速方法

`benchmark.py` 测量 **端到端延迟**（预处理 + 推理 + 后处理）：

1. **预热** — N 次迭代，稳定 GPU 时钟。
2. **测量** — M 次迭代，记录每次调用的墙上时钟时间。
3. **报告** — 平均/中位/最小/最大/标准差延迟，以及 FPS。

| 后端           | 典型 FPS (RTX 3060, YOLOv8s, 640×640) |
|----------------|----------------------------------------|
| PyTorch (FP32) | ~120                                   |
| ONNX (FP16)    | ~180                                   |
| TensorRT (FP16)| ~250+                                  |

> *数值因 GPU 和模型大小而异，请在自己的硬件上实测。*

---

## 通用性说明

本项目**不含任何项目特定的标签、硬编码路径或私有逻辑**，适用于：

- 任意 YOLO 兼容数据集（COCO、VOC、自定义）
- 任意 YOLOv8/YOLO11 版本（n/s/m/l/x）
- 任意类别数量（修改 `dataset.yaml` 中的 `nc` 和 `names`）

---

## 测试

```bash
pip install pytest
python -m pytest tests/ -v
```

---

## 开源协议

MIT License — 可自由用于商业和开源项目。

---

## 相关链接

- [Ultralytics YOLOv8](https://github.com/ultralytics/ultralytics)
- [TensorRT 开发指南](https://docs.nvidia.com/deeplearning/tensorrt/developer-guide/)
- [ONNX Runtime](https://onnxruntime.ai/)

---

🤖 Generated with [Claude Code](https://claude.com/claude-code)
