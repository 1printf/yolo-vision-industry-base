#!/usr/bin/env python3
# ============================================================
# YOLO Vision Industry Base — Model Export Script
# Supports: ONNX, TensorRT, OpenVINO, CoreML, TFLite
# ============================================================

import argparse
import logging
import subprocess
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
log = logging.getLogger("export")


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def load_yaml(path: str) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def run_onnx_simplify(onnx_path: str) -> bool:
    """Run onnx-simplifier on an exported model (optional)."""
    try:
        import onnx
        import onnxsim

        log.info("  Running onnx-simplifier…")
        model = onnx.load(onnx_path)
        model_simp, check = onnxsim.simplify(model)
        if check:
            onnx.save(model_simp, onnx_path)
            log.info("  ONNX simplified ✓")
            return True
        else:
            log.warning("  ONNX simplification check failed, keeping original")
            return False
    except ImportError:
        log.warning("  onnxsim not installed; skipping simplification")
        return False
    except Exception as exc:
        log.warning(f"  ONNX simplification error: {exc}")
        return False


def verify_onnx(onnx_path: str) -> bool:
    """Basic ONNX model structure check."""
    try:
        import onnx

        model = onnx.load(onnx_path)
        onnx.checker.check_model(model)
        log.info(f"  ONNX model verified ✓  (opset={model.opset_import[0].version})")

        # Print I/O shapes
        for inp in model.graph.input:
            shape = [d.dim_value if d.dim_value else "dynamic" for d in inp.type.tensor_type.shape.dim]
            log.info(f"    Input:  {inp.name}  shape={shape}")
        for out in model.graph.output:
            shape = [d.dim_value if d.dim_value else "dynamic" for d in out.type.tensor_type.shape.dim]
            log.info(f"    Output: {out.name}  shape={shape}")

        return True
    except ImportError:
        log.warning("  onnx not installed; skipping verification")
        return True
    except Exception as exc:
        log.error(f"  ONNX verification failed: {exc}")
        return False


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(
        description="YOLOv8/YOLO11 Export — Industry Template"
    )
    parser.add_argument(
        "--weights",
        type=str,
        required=True,
        help="Path to model weights (.pt)",
    )
    parser.add_argument(
        "--format",
        type=str,
        default="onnx",
        choices=["onnx", "engine", "openvino", "coreml", "tflite", "torchscript"],
        help="Export format (default: onnx)",
    )
    parser.add_argument(
        "--imgsz",
        type=int,
        default=640,
        help="Input image size",
    )
    parser.add_argument(
        "--opset",
        type=int,
        default=17,
        help="ONNX opset version",
    )
    parser.add_argument(
        "--dynamic",
        action="store_true",
        default=True,
        help="Enable dynamic batch size",
    )
    parser.add_argument(
        "--no-dynamic",
        action="store_true",
        help="Disable dynamic batch size (static graph)",
    )
    parser.add_argument(
        "--half",
        action="store_true",
        help="Export with FP16 weights",
    )
    parser.add_argument(
        "--simplify",
        action="store_true",
        default=True,
        help="Run onnx-simplifier after export",
    )
    parser.add_argument(
        "--no-simplify",
        action="store_true",
        help="Skip onnx-simplifier",
    )
    parser.add_argument(
        "--nms",
        action="store_true",
        help="Include NMS in exported graph",
    )
    parser.add_argument(
        "--int8",
        action="store_true",
        help="INT8 quantization (TensorRT / OpenVINO / TFLite)",
    )
    parser.add_argument(
        "--workspace",
        type=float,
        default=4.0,
        help="TensorRT workspace size (GB)",
    )
    parser.add_argument(
        "--output",
        type=str,
        default=None,
        help="Custom output directory (default: same dir as weights)",
    )
    parser.add_argument(
        "--all-formats",
        action="store_true",
        help="Export to all supported formats",
    )
    args = parser.parse_args()

    # ------------------------------------------------------------------
    # Validate
    # ------------------------------------------------------------------
    weights_path = Path(args.weights)
    if not weights_path.is_absolute():
        weights_path = Path.cwd() / weights_path
    if not weights_path.exists():
        log.error(f"Weights not found: {weights_path}")
        sys.exit(1)

    log.info(f"Loading model: {weights_path}")
    try:
        model = YOLO(str(weights_path))
    except Exception as exc:
        log.error(f"Failed to load model: {exc}")
        sys.exit(1)

    # ------------------------------------------------------------------
    # Export
    # ------------------------------------------------------------------
    formats = [args.format]
    if args.all_formats:
        formats = ["onnx", "engine", "openvino", "coreml", "tflite", "torchscript"]

    dynamic_flag = not args.no_dynamic
    simplify_flag = not args.no_simplify

    for fmt in formats:
        log.info(f"Exporting to {fmt.upper()}…")

        export_kwargs = {
            "format": fmt,
            "imgsz": args.imgsz,
            "half": args.half,
            "int8": args.int8,
            "device": 0 if fmt == "engine" else None,
        }

        if fmt == "onnx":
            export_kwargs.update({
                "opset": args.opset,
                "dynamic": dynamic_flag,
                "simplify": False,  # we handle simplify manually for better logging
                "nms": args.nms,
            })
        elif fmt == "engine":
            export_kwargs.update({
                "workspace": args.workspace,
                "dynamic": dynamic_flag,
            })
        elif fmt == "openvino":
            export_kwargs.update({
                "half": args.half,
                "int8": args.int8,
            })

        try:
            export_path = model.export(**{k: v for k, v in export_kwargs.items() if v is not None})
        except Exception as exc:
            log.error(f"  {fmt.upper()} export failed: {exc}")
            continue

        log.info(f"  Exported: {export_path}")

        # Optional ONNX simplify
        if fmt == "onnx" and simplify_flag:
            run_onnx_simplify(str(export_path))
            verify_onnx(str(export_path))

        # File size
        file_size = Path(export_path).stat().st_size / (1024 * 1024)
        log.info(f"  File size: {file_size:.2f} MB")

    log.info("Export complete.")


if __name__ == "__main__":
    main()
