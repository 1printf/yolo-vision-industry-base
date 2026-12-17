# YOLO Vision Industry Base

> **Production-ready YOLOv8 / YOLO11 training & deployment template.**
> Train → Validate → Export → Deploy (ONNX / TensorRT C++) → Benchmark.

[![Python](https://img.shields.io/badge/Python-3.10+-blue.svg)](https://www.python.org/)
[![Ultralytics](https://img.shields.io/badge/Ultralytics-YOLOv8%2FYOLO11-blueviolet)](https://github.com/ultralytics/ultralytics)
[![TensorRT](https://img.shields.io/badge/TensorRT-8.6+-green.svg)](https://developer.nvidia.com/tensorrt)
[![License](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

---

## Features

- **Unified Training** — `scripts/train.py` with YAML-driven config: model, optimizer, augmentation, logging.
- **Validation** — `scripts/val.py` outputs mAP@50/75/50-95, per-class AP, speed breakdown.
- **Inference** — `scripts/predict.py` supports image, video, webcam, and directory batch modes.
- **Multi-format Export** — `scripts/export.py` → ONNX, TensorRT, OpenVINO, CoreML, TFLite.
- **TensorRT C++ Engine** — Full C++ inference with pre/post-processing, NMS, and interactive CLI.
- **Benchmark** — `scripts/benchmark.py` measures FPS & latency for PyTorch / ONNX / TensorRT backends.
- **COCO Metrics** — Built-in mAP computation and pycocotools integration.
- **Visualization** — `utils/visualize.py` for bounding boxes, confusion matrices, result grids.
- **Zero Proprietary Logic** — Generic, reusable, ready to fork for any CV project.

---

## Architecture

```mermaid
flowchart TD
    CFG["YAML Configs<br/>dataset.yaml · train_config.yaml · export_config.yaml"]
    TRAIN["Training · scripts/train.py<br/>Ultralytics YOLOv8/YOLO11 · Augmentation &amp; AdamW"]
    VAL["Validation · scripts/val.py<br/>mAP@50/50-95 · Per-Class AP · Confusion Matrix"]
    PRED["Inference · scripts/predict.py<br/>Image / Video / Webcam / Batch"]
    EXP["Export · scripts/export.py<br/>ONNX · TensorRT FP16 · OpenVINO"]
    BENCH["Benchmark · scripts/benchmark.py<br/>PyTorch vs ONNX vs TensorRT Latency"]
    TRT["TensorRT C++ Engine<br/>Letterbox Preprocess → EnqueueV3 → NMS"]

    CFG --> TRAIN --> VAL
    VAL --> PRED
    VAL --> EXP
    VAL --> BENCH
    EXP --> TRT
    EXP --> BENCH

    classDef cfg fill:#1e293b,stroke:#38bdf8,color:#f8fafc
    classDef core fill:#172554,stroke:#60a5fa,color:#f8fafc
    classDef deploy fill:#0f291e,stroke:#34d399,color:#f8fafc
    class CFG cfg
    class TRAIN,VAL,PRED core
    class EXP,BENCH,TRT deploy
```

---

## Project Structure

```
yolo-vision-industry-base/
├── configs/
│   ├── dataset.yaml          # Dataset paths & class definitions
│   ├── train_config.yaml     # Training hyperparameters
│   └── export_config.yaml    # Export settings
├── data/
│   ├── images/
│   │   ├── train/            # Training images
│   │   └── val/              # Validation images
│   └── labels/
│       ├── train/            # YOLO-format .txt labels
│       └── val/
├── scripts/
│   ├── train.py              # Training entry point
│   ├── val.py                # Validation / evaluation
│   ├── predict.py            # Inference (image/video/webcam)
│   ├── export.py             # Model export (ONNX, TRT, etc.)
│   └── benchmark.py          # FPS & latency benchmark
├── tensorrt/
│   ├── CMakeLists.txt        # C++ build config
│   ├── include/
│   │   └── yolov8_trt.h      # TensorRT engine header
│   ├── src/
│   │   └── yolov8_trt.cpp    # Engine implementation
│   └── main.cpp              # CLI inference demo
├── utils/
│   ├── dataset.py            # Custom YOLO-format dataloader
│   ├── metrics.py            # mAP & COCO evaluation
│   └── visualize.py          # Drawing & plotting helpers
├── tests/
│   └── test_export.py        # Config & utility tests
├── requirements.txt
├── .gitignore
└── README.md
```

---

## Quick Start

### 1. Install Dependencies

```bash
# Create virtual environment (Python 3.10+)
python -m venv venv && source venv/bin/activate   # Linux/Mac
# python -m venv venv && venv\Scripts\activate    # Windows

# Install PyTorch (choose your CUDA version)
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121

# Install project dependencies
pip install -r requirements.txt
```

### 2. Prepare Dataset

Organize your data in **YOLO format**:

```
data/
├── images/
│   ├── train/000001.jpg
│   └── val/000002.jpg
└── labels/
    ├── train/000001.txt    # class xc yc w h (normalized)
    └── val/000002.txt
```

Edit `configs/dataset.yaml` — set `path`, `nc`, and `names`.

> **COCO example:** Download COCO128 from [Ultralytics assets](https://github.com/ultralytics/assets/releases) and extract into `data/`.

### 3. Train

```bash
# Basic training
python scripts/train.py --config configs/train_config.yaml

# Override settings via CLI
python scripts/train.py \
    --model yolov8s.pt \
    --epochs 100 \
    --batch 32 \
    --imgsz 640 \
    --device 0

# Choose model variant
python scripts/train.py --model yolov8n.pt   # nano
python scripts/train.py --model yolov8s.pt   # small
python scripts/train.py --model yolov8m.pt   # medium
python scripts/train.py --model yolov8l.pt   # large
python scripts/train.py --model yolov11n.pt  # YOLO11 nano
```

### 4. Validate

```bash
python scripts/val.py \
    --weights runs/train/weights/best.pt \
    --data configs/dataset.yaml \
    --batch 16 \
    --save-json
```

### 5. Predict

```bash
# Single image
python scripts/predict.py test.jpg --weights runs/train/weights/best.pt

# Video file
python scripts/predict.py input.mp4 --weights runs/train/weights/best.pt

# Webcam (default)
python scripts/predict.py

# Directory of images
python scripts/predict.py /path/to/images/ --weights runs/train/weights/best.pt
```

### 6. Export

```bash
# ONNX (dynamic batch, FP32)
python scripts/export.py --weights runs/train/weights/best.pt --format onnx

# ONNX with FP16
python scripts/export.py --weights runs/train/weights/best.pt --format onnx --half

# TensorRT engine
python scripts/export.py --weights runs/train/weights/best.pt --format engine --half

# All formats
python scripts/export.py --weights runs/train/weights/best.pt --all-formats
```

### 7. Benchmark

```bash
# PyTorch
python scripts/benchmark.py --model runs/train/weights/best.pt

# ONNX Runtime
python scripts/benchmark.py --model runs/train/weights/best.onnx

# Save results
python scripts/benchmark.py --model runs/train/weights/best.pt --output results.json
```

---

## TensorRT C++ Deployment

### Prerequisites

- **CUDA** 11.8+ & cuDNN 8.9+
- **TensorRT** 8.6+ ([download](https://developer.nvidia.com/tensorrt))
- **OpenCV** 4.x
- **CMake** 3.18+

### Build

```bash
cd tensorrt/
mkdir build && cd build
cmake .. -DTensorRT_ROOT=/path/to/TensorRT-8.6.1.6
make -j$(nproc)
```

### Usage

```bash
# Image inference
./yolo_trt_infer --engine model.engine --image test.jpg --output result.jpg

# Video inference
./yolo_trt_infer --engine model.engine --video input.mp4

# Benchmark mode
./yolo_trt_infer --engine model.engine --benchmark --iterations 500

# Custom thresholds
./yolo_trt_infer --engine model.engine --image test.jpg --conf 0.4 --iou 0.5
```

### Engine Details

- **Preprocessing:** letterbox resize (keep aspect ratio) → BGR→RGB → normalize [0,1] → CHW.
- **Inference:** TensorRT enqueueV3 with CUDA stream.
- **Postprocessing:** decode YOLOv8 output tensor → confidence threshold → NMS.
- Supports dynamic batch via ONNX export with `--dynamic`.

---

## Configuration Reference

### `configs/dataset.yaml`

| Key     | Description                           |
|---------|---------------------------------------|
| `path`  | Root data directory (relative or abs) |
| `train` | Train image subdirectory              |
| `val`   | Val image subdirectory                |
| `nc`    | Number of classes                     |
| `names` | Dict of `{class_id: "name"}`          |

### `configs/train_config.yaml`

| Section      | Key Hyperparameters                                        |
|--------------|------------------------------------------------------------|
| `model`      | `name` (pretrained weights), `nc`                          |
| `train`      | `epochs`, `batch`, `imgsz`, `workers`, `device`           |
| `optimizer`  | `type`, `lr0`, `lrf`, `momentum`, `weight_decay`          |
| `augment`    | `mosaic`, `mixup`, `hsv_*`, `flip*`, `scale`, `translate` |
| `log`        | `project`, `name`, `save_period`, `save_dir`               |

### CLI Override Precedence

CLI arguments > YAML config > Ultralytics defaults.

---

## Benchmark Methodology

The `benchmark.py` tool measures **end-to-end latency** (preprocess + inference + postprocess):

1. **Warmup** — N iterations to stabilize GPU clocks.
2. **Measurement** — M iterations, recording per-call wall-clock time.
3. **Report** — mean / median / min / max / std latency, and FPS.

| Backend        | Typical Latency / FPS (RTX 3060, YOLOv8s, 640×640) |
|----------------|-----------------------------------------------------|
| PyTorch (FP32) | ~8.3 ms (~120 FPS)                                  |
| ONNX (FP16)    | ~5.5 ms (~180 FPS)                                  |
| TensorRT (FP16)| ~1.4 ms (~700 FPS, pure inference)                  |

> *Reference measurements on RTX 3060; actual end-to-end throughput varies by GPU, batch size, and I/O overhead. Run `scripts/benchmark.py` to benchmark on your own hardware.*

---

## Class-Agnostic Template

This project contains **no project-specific labels, hardcoded paths, or proprietary logic**. It works with:

- Any YOLO-compatible dataset (COCO, VOC, custom)
- Any YOLOv8/YOLO11 variant (n/s/m/l/x)
- Any number of classes (edit `nc` and `names` in `dataset.yaml`)

---

## Testing

```bash
pip install pytest
python -m pytest tests/ -v
```

---

## License

MIT License — use freely in commercial and open-source projects.

---

## Related

- [Ultralytics YOLOv8](https://github.com/ultralytics/ultralytics)
- [TensorRT Developer Guide](https://docs.nvidia.com/deeplearning/tensorrt/developer-guide/)
- [ONNX Runtime](https://onnxruntime.ai/)
