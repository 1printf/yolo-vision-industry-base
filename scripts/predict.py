#!/usr/bin/env python3
# ============================================================
# YOLO Vision Industry Base — Inference / Predict Script
# Supports: single image, video, webcam, image directory
# ============================================================

import argparse
import logging
import sys
from pathlib import Path

import cv2
from ultralytics import YOLO

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-8s | %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
log = logging.getLogger("predict")


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def get_source_type(source: str) -> str:
    """Detect source type: image, video, webcam, or directory."""
    src = source.strip()
    if src.isdigit():
        return "webcam"
    src_path = Path(src)
    if not src_path.exists():
        log.warning(f"Source not found locally, assuming file: {src}")
        return "image"
    if src_path.is_dir():
        return "directory"
    ext = src_path.suffix.lower()
    if ext in {".mp4", ".avi", ".mov", ".mkv", ".webm", ".flv"}:
        return "video"
    if ext in {".jpg", ".jpeg", ".png", ".bmp", ".tiff", ".webp"}:
        return "image"
    return "image"


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(
        description="YOLOv8/YOLO11 Inference — Industry Template"
    )
    parser.add_argument(
        "source",
        type=str,
        nargs="?",
        default="0",
        help="Input source: image path, video path, directory, or webcam index (default: 0)",
    )
    parser.add_argument(
        "--weights",
        type=str,
        default="yolov8n.pt",
        help="Model weights path (default: yolov8n.pt)",
    )
    parser.add_argument(
        "--conf",
        type=float,
        default=0.25,
        help="Confidence threshold",
    )
    parser.add_argument(
        "--iou",
        type=float,
        default=0.45,
        help="IoU threshold for NMS",
    )
    parser.add_argument(
        "--imgsz",
        type=int,
        default=640,
        help="Inference image size",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="0",
        help="Device: 0, 'cpu', 'mps'",
    )
    parser.add_argument(
        "--output",
        type=str,
        default="runs/predict",
        help="Output directory for results",
    )
    parser.add_argument(
        "--show",
        action="store_true",
        help="Display results in window",
    )
    parser.add_argument(
        "--save",
        action="store_true",
        default=True,
        help="Save output images/video",
    )
    parser.add_argument(
        "--nosave",
        action="store_true",
        help="Do NOT save output",
    )
    parser.add_argument(
        "--hide-labels",
        action="store_true",
        help="Hide class labels on boxes",
    )
    parser.add_argument(
        "--hide-conf",
        action="store_true",
        help="Hide confidence scores on boxes",
    )
    parser.add_argument(
        "--line-width",
        type=int,
        default=2,
        help="Bounding box line thickness",
    )
    args = parser.parse_args()

    # ------------------------------------------------------------------
    # Load model
    # ------------------------------------------------------------------
    project_root = Path(__file__).resolve().parent
    weights = args.weights
    if not Path(weights).is_absolute() and not Path(weights).exists():
        weights = str(project_root / weights)

    log.info(f"Loading model: {weights}")
    try:
        model = YOLO(weights)
    except Exception as exc:
        log.error(f"Failed to load model: {exc}")
        sys.exit(1)

    # ------------------------------------------------------------------
    # Detect source type
    # ------------------------------------------------------------------
    source = args.source
    source_type = get_source_type(source)
    log.info(f"Source: {source}  (type: {source_type})")

    # ------------------------------------------------------------------
    # Run inference
    # ------------------------------------------------------------------
    save_flag = not args.nosave

    log.info(
        f"Running inference…  conf={args.conf}  iou={args.iou}  imgsz={args.imgsz}"
    )

    try:
        if source_type == "webcam":
            # Stream with OpenCV for better control
            cap = cv2.VideoCapture(int(source) if source.isdigit() else source)
            if not cap.isOpened():
                log.error(f"Cannot open webcam: {source}")
                sys.exit(1)

            log.info("Webcam stream started — press 'q' to quit")
            while True:
                ret, frame = cap.read()
                if not ret:
                    break
                results = model(
                    frame,
                    conf=args.conf,
                    iou=args.iou,
                    imgsz=args.imgsz,
                    device=args.device,
                    verbose=False,
                )
                annotated = results[0].plot(
                    conf=args.conf,
                    line_width=args.line_width,
                    labels=not args.hide_labels,
                )
                cv2.imshow("YOLO Inference", annotated)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
            cap.release()
            cv2.destroyAllWindows()

        else:
            results = model.predict(
                source=source,
                conf=args.conf,
                iou=args.iou,
                imgsz=args.imgsz,
                device=args.device,
                save=save_flag,
                show=args.show,
                project=args.output,
                name="predict",
                exist_ok=True,
                line_width=args.line_width,
                hide_labels=args.hide_labels,
                hide_conf=args.hide_conf,
            )

    except KeyboardInterrupt:
        log.info("Interrupted by user")
    except Exception as exc:
        log.exception(f"Inference failed: {exc}")
        sys.exit(1)

    # ------------------------------------------------------------------
    # Report
    # ------------------------------------------------------------------
    if source_type != "webcam" and results:
        for i, r in enumerate(results):
            boxes = r.boxes
            if boxes is not None:
                log.info(f"  Image {i}: {len(boxes)} detections")
                if len(boxes) > 0 and hasattr(boxes, "speed"):
                    spd = boxes.speed
                    log.info(
                        f"    Speed — pre: {spd.get('preprocess', 0):.2f}ms  "
                        f"inf: {spd.get('inference', 0):.2f}ms  "
                        f"post: {spd.get('postprocess', 0):.2f}ms"
                    )

    log.info("Inference complete.")


if __name__ == "__main__":
    main()
