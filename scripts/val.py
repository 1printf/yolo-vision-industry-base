#!/usr/bin/env python3
# ============================================================
# YOLO Vision Industry Base — Validation Script
# ============================================================

import argparse
import json
import logging
import sys
from datetime import datetime
from pathlib import Path

import yaml
from ultralytics import YOLO

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-8s | %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
log = logging.getLogger("val")


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def load_yaml(path: str) -> dict:
    """Load a YAML file and return its contents."""
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(
        description="YOLOv8/YOLO11 Validation — Industry Template"
    )
    parser.add_argument(
        "--weights",
        type=str,
        required=True,
        help="Path to trained model weights (.pt)",
    )
    parser.add_argument(
        "--data",
        type=str,
        default="configs/dataset.yaml",
        help="Dataset YAML config path",
    )
    parser.add_argument(
        "--batch",
        type=int,
        default=16,
        help="Batch size for validation",
    )
    parser.add_argument(
        "--imgsz",
        type=int,
        default=640,
        help="Input image size",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="0",
        help="GPU device (0, 1, 'cpu')",
    )
    parser.add_argument(
        "--conf",
        type=float,
        default=0.001,
        help="Confidence threshold",
    )
    parser.add_argument(
        "--iou",
        type=float,
        default=0.6,
        help="IoU threshold for NMS",
    )
    parser.add_argument(
        "--save-json",
        action="store_true",
        help="Save results as JSON",
    )
    parser.add_argument(
        "--output",
        type=str,
        default="runs/val",
        help="Output directory for results",
    )
    args = parser.parse_args()

    # ------------------------------------------------------------------
    # Validate inputs
    # ------------------------------------------------------------------
    project_root = Path(__file__).resolve().parent
    weights_path = project_root / args.weights if not Path(args.weights).is_absolute() else Path(args.weights)
    if not weights_path.exists():
        log.error(f"Weights file not found: {weights_path}")
        sys.exit(1)

    data_path = project_root / args.data
    if not data_path.exists():
        log.error(f"Dataset config not found: {data_path}")
        sys.exit(1)

    # ------------------------------------------------------------------
    # Load model & run validation
    # ------------------------------------------------------------------
    log.info(f"Loading weights: {weights_path}")
    model = YOLO(str(weights_path))

    log.info("Running validation…")
    log.info(f"  data={data_path}  batch={args.batch}  imgsz={args.imgsz}  device={args.device}")

    try:
        metrics = model.val(
            data=str(data_path),
            batch=args.batch,
            imgsz=args.imgsz,
            device=args.device,
            conf=args.conf,
            iou=args.iou,
            save_json=args.save_json,
            project=args.output,
            name=f"val_{datetime.now().strftime('%Y%m%d_%H%M%S')}",
        )
    except Exception as exc:
        log.exception(f"Validation failed: {exc}")
        sys.exit(1)

    # ------------------------------------------------------------------
    # Report
    # ------------------------------------------------------------------
    log.info("=" * 50)
    log.info("Validation Results")
    log.info("=" * 50)

    # mAP metrics
    map50 = getattr(metrics.box, "map50", 0.0)
    map75 = getattr(metrics.box, "map75", 0.0)
    map50_95 = getattr(metrics.box, "map", 0.0)

    log.info(f"  mAP@50:       {map50:.4f}")
    log.info(f"  mAP@75:       {map75:.4f}")
    log.info(f"  mAP@50-95:    {map50_95:.4f}")

    # Per-class metrics (if available)
    ap_class = getattr(metrics.box, "ap_class_index", None)
    ap_per_class = getattr(metrics.box, "ap", None)
    if ap_per_class is not None and len(ap_per_class) > 0:
        log.info("  Per-class AP@50-95:")
        data_cfg = load_yaml(str(data_path))
        names = data_cfg.get("names", {})
        for idx, ap in enumerate(ap_per_class):
            cls_id = int(ap_class[idx]) if ap_class is not None else idx
            cls_name = names.get(cls_id, f"class_{cls_id}")
            log.info(f"    {cls_id:3d} {cls_name:20s} {ap:.4f}")

    # Speed
    speed = getattr(metrics, "speed", None)
    if speed:
        log.info(f"  Speed — preprocess: {speed.get('preprocess', 0):.2f}ms  "
                 f"inference: {speed.get('inference', 0):.2f}ms  "
                 f"postprocess: {speed.get('postprocess', 0):.2f}ms")

    # Save summary JSON
    out_dir = Path(args.output)
    out_dir.mkdir(parents=True, exist_ok=True)
    summary = {
        "weights": str(weights_path),
        "data": str(data_path),
        "imgsz": args.imgsz,
        "batch": args.batch,
        "map50": map50,
        "map75": map75,
        "map50_95": map50_95,
        "speed_ms": speed if speed else {},
    }
    summary_path = out_dir / "metrics_summary.json"
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    log.info(f"Summary saved to: {summary_path}")

    log.info("Validation complete.")


if __name__ == "__main__":
    main()
