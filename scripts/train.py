#!/usr/bin/env python3
# ============================================================
# YOLO Vision Industry Base — Training Script
# Compatible: YOLOv8 / YOLO11 via Ultralytics
# ============================================================

import argparse
import logging
import sys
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
log = logging.getLogger("train")


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def load_yaml(path: str) -> dict:
    """Load a YAML file and return its contents."""
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def resolve_dataset_config(data_cfg: dict, project_root: Path) -> dict:
    """Adjust dataset paths so they are relative to project_root."""
    data_path = Path(data_cfg.get("path", "../data"))
    if not data_path.is_absolute():
        data_path = project_root / data_path
    data_cfg["path"] = str(data_path.resolve())
    return data_cfg


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(
        description="YOLOv8/YOLO11 Training — Industry Template"
    )
    parser.add_argument(
        "--config",
        type=str,
        default="configs/train_config.yaml",
        help="Path to training YAML config",
    )
    parser.add_argument(
        "--data",
        type=str,
        default=None,
        help="Override dataset YAML path",
    )
    parser.add_argument(
        "--model",
        type=str,
        default=None,
        help="Override model weights (e.g. yolov8n.pt, yolov11m.pt)",
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=None,
        help="Override number of epochs",
    )
    parser.add_argument(
        "--batch",
        type=int,
        default=None,
        help="Override batch size",
    )
    parser.add_argument(
        "--imgsz",
        type=int,
        default=None,
        help="Override image size",
    )
    parser.add_argument(
        "--device",
        type=str,
        default=None,
        help="Override device (0, 1, 'cpu')",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        default=None,
        help="Resume from last checkpoint",
    )
    args = parser.parse_args()

    # ------------------------------------------------------------------
    # Load configuration
    # ------------------------------------------------------------------
    project_root = Path(__file__).resolve().parent
    config_path = project_root / args.config
    if not config_path.exists():
        log.error(f"Config file not found: {config_path}")
        sys.exit(1)

    cfg = load_yaml(str(config_path))
    log.info(f"Loaded config: {config_path}")

    # Model
    model_name = args.model or cfg["model"]["name"]
    nc = cfg["model"].get("nc", 80)

    # Data
    data_yaml = args.data or cfg["data"]
    data_path = project_root / data_yaml
    if not data_path.exists():
        log.error(f"Dataset config not found: {data_path}")
        sys.exit(1)

    # Resolve dataset paths relative to project
    data_cfg = load_yaml(str(data_path))
    data_cfg = resolve_dataset_config(data_cfg, project_root)

    # Write resolved dataset yaml to temp so ultralytics can read it
    tmp_data_yaml = project_root / "configs" / "_resolved_dataset.yaml"
    with open(tmp_data_yaml, "w", encoding="utf-8") as f:
        yaml.dump(data_cfg, f, default_flow_style=False, allow_unicode=True)

    # ------------------------------------------------------------------
    # Build training kwargs (merge config + CLI overrides)
    # ------------------------------------------------------------------
    tcfg = cfg["train"]
    opt_cfg = cfg.get("optimizer", {})
    aug_cfg = cfg.get("augment", {})
    log_cfg = cfg.get("log", {})

    train_kwargs = {
        # Core
        "data": str(tmp_data_yaml),
        "epochs": args.epochs if args.epochs is not None else tcfg["epochs"],
        "batch": args.batch if args.batch is not None else tcfg["batch"],
        "imgsz": args.imgsz if args.imgsz is not None else tcfg["imgsz"],
        "workers": tcfg.get("workers", 8),
        "device": args.device if args.device is not None else tcfg.get("device", 0),
        "resume": args.resume if args.resume is not None else tcfg.get("resume", False),
        "pretrained": tcfg.get("pretrained", True),
        # Optimizer
        "optimizer": opt_cfg.get("type", "AdamW"),
        "lr0": opt_cfg.get("lr0", 0.001),
        "lrf": opt_cfg.get("lrf", 0.01),
        "momentum": opt_cfg.get("momentum", 0.937),
        "weight_decay": opt_cfg.get("weight_decay", 0.0005),
        "warmup_epochs": opt_cfg.get("warmup_epochs", 3.0),
        "warmup_momentum": opt_cfg.get("warmup_momentum", 0.8),
        "warmup_bias_lr": opt_cfg.get("warmup_bias_lr", 0.1),
        # Augmentation
        "hsv_h": aug_cfg.get("hsv_h", 0.015),
        "hsv_s": aug_cfg.get("hsv_s", 0.7),
        "hsv_v": aug_cfg.get("hsv_v", 0.4),
        "degrees": aug_cfg.get("degrees", 0.0),
        "translate": aug_cfg.get("translate", 0.1),
        "scale": aug_cfg.get("scale", 0.5),
        "shear": aug_cfg.get("shear", 0.0),
        "perspective": aug_cfg.get("perspective", 0.0),
        "flipud": aug_cfg.get("flipud", 0.0),
        "fliplr": aug_cfg.get("fliplr", 0.5),
        "mosaic": aug_cfg.get("mosaic", 1.0),
        "mixup": aug_cfg.get("mixup", 0.0),
        "copy_paste": aug_cfg.get("copy_paste", 0.0),
        # Logging
        "project": log_cfg.get("project", "yolo-vision-industry-base"),
        "name": log_cfg.get("name", "train"),
        "exist_ok": log_cfg.get("exist_ok", False),
        "save_period": log_cfg.get("save_period", 10),
    }

    # ------------------------------------------------------------------
    # Train
    # ------------------------------------------------------------------
    log.info(f"Loading model: {model_name}")
    model = YOLO(model_name)

    log.info("Starting training…")
    log.info(
        f"  epochs={train_kwargs['epochs']}  batch={train_kwargs['batch']}  "
        f"imgsz={train_kwargs['imgsz']}  device={train_kwargs['device']}"
    )

    try:
        results = model.train(**train_kwargs)
    except KeyboardInterrupt:
        log.warning("Training interrupted by user")
        sys.exit(0)
    except Exception as exc:
        log.exception(f"Training failed: {exc}")
        sys.exit(1)

    log.info("Training complete.")
    log.info(f"Best model saved at: {results.save_dir / 'weights' / 'best.pt'}")

    # Cleanup temp file
    tmp_data_yaml.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
