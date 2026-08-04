#!/usr/bin/env python3
# ============================================================
# YOLO Vision Industry Base — Export & Inference Smoke Tests
# Run:  python -m pytest tests/ -v
# ============================================================

import json
import tempfile
from pathlib import Path

import numpy as np
import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent


# ------------------------------------------------------------------
# Helpers
# ------------------------------------------------------------------
def load_yaml(path: str) -> dict:
    import yaml
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


# ------------------------------------------------------------------
# Config validation
# ------------------------------------------------------------------
class TestConfigs:
    """Validate config file structure."""

    def test_dataset_yaml_exists(self):
        cfg_path = PROJECT_ROOT / "configs" / "dataset.yaml"
        assert cfg_path.exists(), f"Missing: {cfg_path}"

    def test_dataset_yaml_structure(self):
        cfg_path = PROJECT_ROOT / "configs" / "dataset.yaml"
        cfg = load_yaml(str(cfg_path))
        assert "path" in cfg, "dataset.yaml missing 'path'"
        assert "train" in cfg, "dataset.yaml missing 'train'"
        assert "val" in cfg, "dataset.yaml missing 'val'"
        assert "nc" in cfg, "dataset.yaml missing 'nc'"
        assert "names" in cfg, "dataset.yaml missing 'names'"
        assert len(cfg["names"]) == cfg["nc"], (
            f"nc={cfg['nc']} but names has {len(cfg['names'])} entries"
        )

    def test_train_config_exists(self):
        cfg_path = PROJECT_ROOT / "configs" / "train_config.yaml"
        assert cfg_path.exists(), f"Missing: {cfg_path}"

    def test_train_config_structure(self):
        cfg = load_yaml(str(PROJECT_ROOT / "configs" / "train_config.yaml"))
        assert "model" in cfg
        assert "train" in cfg
        assert "optimizer" in cfg
        assert "augment" in cfg

    def test_export_config_exists(self):
        assert (PROJECT_ROOT / "configs" / "export_config.yaml").exists()


# ------------------------------------------------------------------
# Utility module tests
# ------------------------------------------------------------------
class TestUtils:
    """Test utility functions."""

    def test_imports(self):
        """All util modules can be imported."""
        from utils.dataset import YOLODataset, create_dataloader
        from utils.metrics import compute_map, COCOEvaluator, compute_ap, box_iou
        from utils.visualize import draw_boxes, plot_confusion_matrix, create_result_grid

    def test_box_iou(self):
        from utils.metrics import box_iou

        box_a = np.array([[0, 0, 10, 10], [5, 5, 15, 15]], dtype=np.float32)
        box_b = np.array([[0, 0, 10, 10]], dtype=np.float32)

        iou = box_iou(box_a, box_b)
        assert iou.shape == (2, 1)
        assert abs(iou[0, 0] - 1.0) < 1e-6  # identical box
        assert iou[1, 0] < 1.0  # partial overlap

    def test_compute_ap(self):
        from utils.metrics import compute_ap

        recalls = np.array([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
        precisions = np.array([1.0, 0.9, 0.8, 0.7, 0.6, 0.5])
        ap = compute_ap(recalls, precisions)
        assert 0.0 <= ap <= 1.0
        assert ap > 0.5  # reasonable precision at all recall levels

    def test_compute_map_empty(self):
        from utils.metrics import compute_map

        result = compute_map([], [], num_classes=80)
        assert result["mAP@50"] >= 0.0

    def test_draw_boxes(self):
        from utils.visualize import draw_boxes

        img = np.zeros((480, 640, 3), dtype=np.uint8)
        boxes = np.array([[100, 100, 200, 200], [300, 300, 400, 400]], dtype=np.float32)
        annotated = draw_boxes(
            img, boxes,
            class_ids=[0, 1],
            confidences=[0.9, 0.5],
            class_names={0: "cat", 1: "dog"},
        )
        assert annotated.shape == img.shape
        # Pixels should have changed where boxes were drawn
        assert not np.array_equal(annotated, img)

    def test_create_result_grid(self):
        from utils.visualize import create_result_grid

        imgs = [np.zeros((100, 100, 3), dtype=np.uint8) for _ in range(6)]
        grid = create_result_grid(imgs, cols=3)
        assert grid.shape[0] > 200  # 2 rows
        assert grid.shape[1] > 300  # 3 cols


# ------------------------------------------------------------------
# Config resolve
# ------------------------------------------------------------------
class TestPaths:
    """Verify directory structure."""

    DIRS = [
        "configs",
        "data/images/train",
        "data/images/val",
        "data/labels/train",
        "data/labels/val",
        "scripts",
        "utils",
        "tensorrt/include",
        "tensorrt/src",
        "tests",
    ]

    @pytest.mark.parametrize("subdir", DIRS)
    def test_directory_exists(self, subdir):
        path = PROJECT_ROOT / subdir
        assert path.is_dir(), f"Missing directory: {path}"


# ------------------------------------------------------------------
# .gitignore
# ------------------------------------------------------------------
class TestGitignore:
    def test_gitignore_exists(self):
        assert (PROJECT_ROOT / ".gitignore").exists()

    def test_gitignore_covers_weights(self):
        content = (PROJECT_ROOT / ".gitignore").read_text()
        assert "*.pt" in content
        assert "*.onnx" in content
        assert "*.engine" in content


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
