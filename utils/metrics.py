#!/usr/bin/env python3
# ============================================================
# YOLO Vision Industry Base — Evaluation Metrics
# mAP@50, mAP@75, mAP@50-95 (COCO-style), confusion matrix
# ============================================================

from typing import Dict, List, Tuple

import numpy as np


# ------------------------------------------------------------------
# IoU
# ------------------------------------------------------------------
def box_iou(box_a: np.ndarray, box_b: np.ndarray) -> np.ndarray:
    """
    Compute pairwise IoU between two sets of boxes.

    Args:
        box_a: [N, 4]  xyxy format
        box_b: [M, 4]  xyxy format

    Returns:
        iou:  [N, M]
    """
    # Intersection
    lt = np.maximum(box_a[:, None, :2], box_b[None, :, :2])
    rb = np.minimum(box_a[:, None, 2:], box_b[None, :, 2:])
    wh = np.maximum(0.0, rb - lt)
    inter = wh[:, :, 0] * wh[:, :, 1]

    # Union
    area_a = (box_a[:, 2] - box_a[:, 0]) * (box_a[:, 3] - box_a[:, 1])
    area_b = (box_b[:, 2] - box_b[:, 0]) * (box_b[:, 3] - box_b[:, 1])
    union = area_a[:, None] + area_b[None, :] - inter

    return inter / (union + 1e-16)


# ------------------------------------------------------------------
# Precision & Recall at a single IoU threshold
# ------------------------------------------------------------------
def compute_ap(
    recalls: np.ndarray,
    precisions: np.ndarray,
) -> float:
    """
    Compute Average Precision using 101-point interpolation (COCO-style).

    Args:
        recalls:    sorted recall values.
        precisions: corresponding precision values (same length).

    Returns:
        AP: scalar.
    """
    # 101-point interpolation
    ap = 0.0
    for t in np.linspace(0, 1, 101):
        p = np.max(precisions[recalls >= t]) if np.any(recalls >= t) else 0.0
        ap += p / 101.0
    return float(ap)


def compute_map(
    predictions: List[Dict],
    ground_truth: List[Dict],
    num_classes: int,
    iou_thresholds: List[float] = None,
) -> Dict[str, float]:
    """
    Compute COCO-style mAP metrics.

    Args:
        predictions:  list of per-image dicts:
                      {"boxes": [[x1,y1,x2,y2]...], "scores": [...], "labels": [...]}
        ground_truth: list of per-image dicts:
                      {"boxes": [[x1,y1,x2,y2]...], "labels": [...]}
        num_classes:  total number of classes.
        iou_thresholds: IoU list; defaults to [0.5, 0.75] + 0.05:0.05:0.95.

    Returns:
        dict with mAP@50, mAP@75, mAP@50-95.
    """
    if iou_thresholds is None:
        iou_thresholds = [0.5, 0.75] + list(np.arange(0.5, 1.0, 0.05))

    aps = {}
    for iou_t in iou_thresholds:
        aps_iou = []
        for cls_id in range(num_classes):
            # Collect all predictions and GT for this class
            all_scores = []
            all_matched = []
            num_gt_total = 0

            for img_pred, img_gt in zip(predictions, ground_truth):
                # GT boxes for this class
                gt_mask = np.array(img_gt["labels"]) == cls_id
                gt_boxes = np.array(img_gt["boxes"])[gt_mask]
                num_gt_total += len(gt_boxes)

                # Pred boxes for this class
                pred_mask = np.array(img_pred["labels"]) == cls_id
                pred_boxes = np.array(img_pred["boxes"])[pred_mask]
                pred_scores = np.array(img_pred["scores"])[pred_mask]

                if len(pred_boxes) == 0:
                    continue

                # Sort preds by confidence
                order = np.argsort(pred_scores)[::-1]
                pred_boxes = pred_boxes[order]
                pred_scores = pred_scores[order]

                if len(gt_boxes) > 0:
                    ious = box_iou(pred_boxes, gt_boxes)
                    matched_gt = set()
                    for p_idx, iou_row in enumerate(ious):
                        best_iou = iou_row.max()
                        best_gt = iou_row.argmax()
                        if best_iou >= iou_t and best_gt not in matched_gt:
                            all_matched.append((pred_scores[p_idx], True))
                            matched_gt.add(best_gt)
                        else:
                            all_matched.append((pred_scores[p_idx], False))
                else:
                    for s in pred_scores:
                        all_matched.append((s, False))

            if not all_matched:
                aps_iou.append(0.0)
                continue

            all_matched.sort(key=lambda x: x[0], reverse=True)
            tp = np.array([1 if m else 0 for _, m in all_matched])
            fp = 1 - tp
            tp_cum = np.cumsum(tp)
            fp_cum = np.cumsum(fp)

            recalls = tp_cum / (num_gt_total + 1e-16)
            precisions = tp_cum / (tp_cum + fp_cum + 1e-16)

            ap = compute_ap(recalls, precisions)
            aps_iou.append(ap)

        key = f"mAP@{int(iou_t * 100)}" if iou_t in {0.5, 0.75} else f"mAP@{iou_t:.2f}"
        aps[key] = float(np.mean(aps_iou))

    # Aggregate
    map50 = aps.get("mAP@50", 0.0)
    map75 = aps.get("mAP@75", 0.0)
    map_all = float(np.mean(list(aps.values())))

    return {
        "mAP@50": map50,
        "mAP@75": map75,
        "mAP@50-95": map_all,
        "per_iou": aps,
    }


# ------------------------------------------------------------------
# COCO Evaluator wrapper
# ------------------------------------------------------------------
class COCOEvaluator:
    """
    Wrapper around pycocotools for COCO-format evaluation.
    Requires: pip install pycocotools
    """

    def __init__(self, annotation_json: str):
        """
        Args:
            annotation_json: Path to COCO-format annotation file.
        """
        self.annotation_json = annotation_json
        self._coco_gt = None

    def load_gt(self):
        """Load COCO ground-truth."""
        try:
            from pycocotools.coco import COCO
            self._coco_gt = COCO(self.annotation_json)
        except ImportError:
            raise ImportError("pycocotools not installed: pip install pycocotools")
        return self._coco_gt

    def evaluate(self, result_json: str) -> Dict:
        """
        Run COCO evaluation.

        Args:
            result_json: Path to COCO-format detection results.

        Returns:
            Dict of metrics.
        """
        from pycocotools.coco import COCO
        from pycocotools.cocoeval import COCOeval

        if self._coco_gt is None:
            self.load_gt()

        coco_dt = self._coco_gt.loadRes(result_json)
        coco_eval = COCOeval(self._coco_gt, coco_dt, "bbox")
        coco_eval.evaluate()
        coco_eval.accumulate()
        coco_eval.summarize()

        return {
            "mAP@50-95": coco_eval.stats[0],
            "mAP@50": coco_eval.stats[1],
            "mAP@75": coco_eval.stats[2],
            "mAP_small": coco_eval.stats[3],
            "mAP_medium": coco_eval.stats[4],
            "mAP_large": coco_eval.stats[5],
            "AR@1": coco_eval.stats[6],
            "AR@10": coco_eval.stats[7],
            "AR@100": coco_eval.stats[8],
        }
