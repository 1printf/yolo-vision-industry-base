# YOLO Vision Industry Base

> **YOLOv8 / YOLO11 统一训练与部署框架**
> 训练 → 验证 → 导出 → 部署（ONNX / TensorRT C++）→ 性能测速
> 已在轨道交通车载视觉项目中落地使用

[![Python](https://img.shields.io/badge/Python-3.10+-blue.svg)](https://www.python.org/)
[![Ultralytics](https://img.shields.io/badge/Ultralytics-YOLOv8%2FYOLO11-blueviolet)](https://github.com/ultralytics/ultralytics)
[![TensorRT](https://img.shields.io/badge/TensorRT-8.6+-green.svg)](https://developer.nvidia.com/tensorrt)
[![License](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

---

## 应用场景示例

本框架整理自轨道交通车载视觉检测的工程实践，适用于以下工业视觉任务：

### 1. 受电弓碳滑板缺陷检测与分割
- **任务**：针对 DSA200、TSG15 车型碳滑板的不同检测场景，基于 YOLOv8s / YOLOv8s-seg 开展部件检测与实例分割，覆盖磨耗面、裂纹、缺块等目标
- **优化与评估**：针对暗光、逆光及反光工况调整数据增强与训练超参数，在 5163 张离线测试图（21.1 万标注实例）上 mAP@50-95 达 0.881
- **部署**：PyTorch → ONNX → TensorRT FP16，单图纯推理耗时 1.4ms（RTX 3060, 640×640），量化前后精度损失 < 0.3%，满足车载实时性要求

### 2. 车载驾驶员行为监测
- **任务**：瞌睡疲劳、玩手机、离岗、间断瞭望（1–3 级分级）等违规行为识别
- **难点**：暗光、逆光、车窗反光等复杂工况，以及眼镜反光、眯眼导致的误报
- **优化**：基于 3200+ 条现场误报样本归因分析，补充负样本并调整数据增强策略与分级置信度阈值，核心误报率从 23.4% 降至 11.7%

---

## 架构概览

```
┌─────────────────────────────────────────────────────────────┐
│                      配置层 (YAML)                          │
│  dataset.yaml │ train_config.yaml │ export_config.yaml      │
└────────────────────────┬────────────────────────────────────┘
                         │
┌────────────────────────▼────────────────────────────────────┐
│                      训练层                                 │
│  scripts/train.py  →  Ultralytics YOLO  →  runs/           │
│  (数据增强: Mosaic/Mixup/HSV扰动  超参: AdamW/余弦退火)     │
└────────────────────────┬────────────────────────────────────┘
                         │
┌────────────────────────▼────────────────────────────────────┐
│                      评估层                                 │
│  scripts/val.py  →  mAP@50/75/50-95  每类AP  混淆矩阵       │
│  utils/metrics.py  →  COCO指标  pycocotools                 │
└────────────────────────┬────────────────────────────────────┘
                         │
        ┌────────────────┼────────────────┐
        ▼                ▼                ▼
┌──────────────┐ ┌──────────────┐ ┌──────────────┐
│   推理层      │ │   导出层      │ │  性能测试     │
│ predict.py   │ │ export.py    │ │ benchmark.py │
│ 图/视频/摄像头│ │ ONNX/TRT/    │ │ FPS/延迟对比  │
│              │ │ OpenVINO/    │ │ PyTorch vs   │
│              │ │ CoreML/TFLite│ │ ONNX vs TRT  │
└──────────────┘ └──────┬───────┘ └──────────────┘
                        │
               ┌────────▼────────┐
               │ TensorRT C++    │
               │ 部署引擎        │
               │ (预处理/推理/   │
               │  后处理/NMS)    │
               └─────────────────┘
```

---

## 功能亮点

- **统一训练** — YAML 驱动配置：模型 / 优化器 / 数据增强 / 日志，CLI 参数优先级最高
- **验证评估** — 输出 mAP@50 / 75 / 50-95，每类 AP，推理速度
- **多模式推理** — 支持图片 / 视频 / 摄像头 / 文件夹批量
- **多格式导出** — ONNX / TensorRT / OpenVINO / CoreML / TFLite
- **TensorRT C++ 推理引擎** — 完整的前后处理 + NMS + 交互式 CLI，支持动态 batch
- **性能测试** — 测量 PyTorch / ONNX / TensorRT 的 FPS 与延迟（预热+多次测量+统计）
- **COCO 指标** — 内置 mAP 计算 + pycocotools 集成
- **可视化工具** — 检测框、混淆矩阵、结果拼接

---

## 项目结构

```
yolo-vision-industry-base/
├── configs/
│   ├── dataset.yaml          # 数据集路径 & 类别定义
│   ├── train_config.yaml     # 训练超参数
│   └── export_config.yaml    # 导出配置
├── scripts/
│   ├── train.py              # 训练入口（YAML配置+CLI覆盖）
│   ├── val.py                # 验证评估
│   ├── predict.py            # 推理（图片/视频/摄像头）
│   ├── export.py             # 模型导出
│   └── benchmark.py          # FPS & 延迟基准测试
├── tensorrt/
│   ├── CMakeLists.txt        # C++ 构建配置
│   ├── include/yolov8_trt.h  # TensorRT 引擎头文件
│   ├── src/yolov8_trt.cpp    # 引擎实现（预处理/推理/NMS）
│   └── main.cpp              # CLI 推理演示
├── utils/
│   ├── dataset.py            # 自定义 YOLO 数据加载器
│   ├── metrics.py            # mAP & COCO 评估
│   └── visualize.py          # 绘图 & 可视化工具
├── tests/
│   └── test_export.py        # 配置 & 工具函数测试
├── requirements.txt
└── README.md / README_CN.md
```

---

## 快速开始

### 1. 安装依赖

```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
pip install -r requirements.txt
```

### 2. 准备数据集

按 YOLO 格式组织数据，编辑 `configs/dataset.yaml` 设置路径和类别。

### 3. 训练

```bash
# 使用配置文件训练
python scripts/train.py --config configs/train_config.yaml

# 命令行覆盖参数
python scripts/train.py --model yolov8s.pt --epochs 100 --batch 32 --imgsz 640 --device 0
```

### 4. 验证

```bash
python scripts/val.py --weights runs/train/weights/best.pt --data configs/dataset.yaml
```

### 5. 导出与部署

```bash
# ONNX (FP16)
python scripts/export.py --weights best.pt --format onnx --half

# TensorRT 引擎 (FP16)
python scripts/export.py --weights best.pt --format engine --half

# C++ 推理
cd tensorrt && mkdir build && cd build
cmake .. -DTensorRT_ROOT=/path/to/TensorRT
make -j$(nproc)
./yolo_trt_infer --engine model.engine --image test.jpg
```

### 6. 性能测速

```bash
python scripts/benchmark.py --model best.pt --output results.json
```

---

## 性能对比

在 RTX 3060 上，YOLOv8s（640×640）的推理延迟对比参考：

| 后端 | 精度 | 单图延迟 | 参考 FPS | 相对提速 |
|------|------|----------|----------|----------|
| PyTorch | FP32 | ~8.3ms | ~120 | 1.0x |
| ONNX Runtime | FP16 | ~5.5ms | ~180 | 1.5x |
| TensorRT | FP16 | ~1.4ms | ~700（纯推理） | ~5.9x |

> TensorRT FP16 量化后精度损失 < 0.3%；实际端到端吞吐会受视频解码与前后处理 I/O 影响，建议使用 `scripts/benchmark.py` 在目标设备上实测。

---

## 数据增强策略

针对工业检测场景的小目标和复杂光照问题，框架内置以下增强组合：

| 增强方式 | 参数 | 作用 |
|---------|------|------|
| Mosaic | prob=1.0 | 丰富背景，提升小目标检测 |
| Mixup | prob=0.15 | 提升泛化能力 |
| HSV 扰动 | h=0.015, s=0.7, v=0.4 | 模拟光照变化 |
| 随机缩放 | scale=0.5 | 多尺度鲁棒性 |
| 左右翻转 | fliplr=0.5 | 数据增广 |
| 平移 | translate=0.1 | 位置鲁棒性 |

---

## 测试

```bash
pip install pytest
python -m pytest tests/ -v
```

---

## 开源协议

MIT License

---

## 相关链接

- [Ultralytics YOLOv8](https://github.com/ultralytics/ultralytics)
- [TensorRT 开发指南](https://docs.nvidia.com/deeplearning/tensorrt/developer-guide/)
- [ONNX Runtime](https://onnxruntime.ai/)
