#!/usr/bin/env python3
# ============================================================
# YOLO Vision Industry Base — Visualization Utilities
# ============================================================

from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np


# ------------------------------------------------------------------
# Color palette (vibrant, distinguishable)
# ------------------------------------------------------------------
COLORS = [
    (0, 255, 0), (255, 0, 0), (0, 0, 255), (255, 255, 0),
    (255, 0, 255), (0, 255, 255), (128, 255, 0), (255, 128, 0),
    (0, 128, 255), (128, 0, 255), (255, 0, 128), (0, 255, 128),
    (192, 192, 0), (192, 0, 192), (0, 192, 192), (128, 128, 255),
    (255, 128, 128), (128, 255, 128), (255, 255, 128), (128, 128, 128),
]


def get_color(class_id: int) -> Tuple[int, int, int]:
    """Return a consistent color for a class index."""
    return COLORS[class_id % len(COLORS)]


# ------------------------------------------------------------------
# Draw bounding boxes
# ------------------------------------------------------------------
def draw_boxes(
    image: np.ndarray,
    boxes: np.ndarray,          # [N, 4]  xyxy pixel coords
    class_ids: List[int] = None,
    confidences: List[float] = None,
    class_names: Dict[int, str] = None,
    line_width: int = 2,
    font_scale: float = 0.5,
    hide_labels: bool = False,
    hide_conf: bool = False,
) -> np.ndarray:
    """
    Draw bounding boxes on an image.

    Args:
        image:      BGR image [H, W, 3].
        boxes:      [N, 4] xyxy boxes (pixel coords).
        class_ids:  list of class ints (length N).
        confidences: list of scores (length N).
        class_names: dict {id: name}.
        line_width: box border thickness.
        font_scale: label font scale.
        hide_labels: don't draw class name.
        hide_conf:   don't draw confidence.

    Returns:
        Annotated image (copy).
    """
    img = image.copy()

    N = len(boxes)
    if class_ids is None:
        class_ids = [0] * N
    if confidences is None:
        confidences = [1.0] * N
    if class_names is None:
        class_names = {}

    for box, cls_id, conf in zip(boxes, class_ids, confidences):
        x1, y1, x2, y2 = map(int, box[:4])
        color = get_color(cls_id)

        # Box
        cv2.rectangle(img, (x1, y1), (x2, y2), color, line_width)

        # Label
        if not hide_labels or not hide_conf:
            name = class_names.get(cls_id, f"cls_{cls_id}")
            parts = []
            if not hide_labels:
                parts.append(name)
            if not hide_conf:
                parts.append(f"{conf:.2f}")
            label = " ".join(parts)

            (tw, th), baseline = cv2.getTextSize(
                label, cv2.FONT_HERSHEY_SIMPLEX, font_scale, 1
            )
            cv2.rectangle(
                img,
                (x1, y1 - th - baseline - 3),
                (x1 + tw, y1),
                color,
                cv2.FILLED,
            )
            cv2.putText(
                img, label,
                (x1, y1 - baseline - 1),
                cv2.FONT_HERSHEY_SIMPLEX,
                font_scale,
                (255, 255, 255),
                1,
            )

    return img


# ------------------------------------------------------------------
# Confusion Matrix
# ------------------------------------------------------------------
def plot_confusion_matrix(
    confusion: np.ndarray,
    class_names: List[str],
    output_path: str,
    normalize: bool = True,
    figsize: Tuple[int, int] = (12, 10),
) -> None:
    """
    Plot a confusion matrix and save it.

    Args:
        confusion:   [C, C] confusion matrix.
        class_names: list of class name strings.
        output_path: where to save the PNG.
        normalize:   row-normalize the matrix.
    """
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        raise ImportError("matplotlib required: pip install matplotlib")

    if normalize:
        row_sums = confusion.sum(axis=1, keepdims=True)
        confusion = confusion / (row_sums + 1e-16)

    fig, ax = plt.subplots(figsize=figsize)
    im = ax.imshow(confusion, cmap="Blues", aspect="auto")

    # Labels
    ax.set_xticks(range(len(class_names)))
    ax.set_yticks(range(len(class_names)))
    ax.set_xticklabels(class_names, rotation=90, fontsize=8)
    ax.set_yticklabels(class_names, fontsize=8)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Ground Truth")
    ax.set_title("Confusion Matrix")

    plt.colorbar(im, ax=ax)
    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close()


# ------------------------------------------------------------------
# Mosaic grid of inference results
# ------------------------------------------------------------------
def create_result_grid(
    images: List[np.ndarray],
    cols: int = 4,
    gap: int = 4,
    bg_color: Tuple[int, int, int] = (40, 40, 40),
) -> np.ndarray:
    """
    Arrange annotated images into a grid.

    Args:
        images: list of BGR images (should all be same size).
        cols:   number of columns.
        gap:    spacing between images.
        bg_color: background color.

    Returns:
        Grid image.
    """
    if not images:
        return np.zeros((100, 100, 3), dtype=np.uint8)

    h, w = images[0].shape[:2]
    rows = (len(images) + cols - 1) // cols

    grid_h = rows * h + (rows + 1) * gap
    grid_w = cols * w + (cols + 1) * gap
    grid = np.full((grid_h, grid_w, 3), bg_color, dtype=np.uint8)

    for i, img in enumerate(images):
        r, c = divmod(i, cols)
        y = gap + r * (h + gap)
        x = gap + c * (w + gap)
        img_resized = cv2.resize(img, (w, h)) if img.shape[:2] != (h, w) else img
        grid[y : y + h, x : x + w] = img_resized

    return grid
