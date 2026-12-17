#!/usr/bin/env python3
# ============================================================
# YOLO Vision Industry Base — Custom Dataset Loader
# Supports YOLO-format label files (normalized xywh class-normalized)
# ============================================================

import logging
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
import yaml
from torch.utils.data import Dataset

log = logging.getLogger("dataset")


class YOLODataset(Dataset):
    """
    PyTorch Dataset for YOLO-format data.

    Directory layout:
        data/
          images/train/   ← image files
          labels/train/   ← .txt files with same stem

    Label format (per line):
        class_id x_center y_center width height
        (all normalized to [0,1], relative to image w/h)
    """

    def __init__(
        self,
        data_yaml: str,
        split: str = "train",
        imgsz: int = 640,
        augment: bool = False,
        cache: bool = False,
    ):
        """
        Args:
            data_yaml: Path to dataset config YAML.
            split:     'train' or 'val'.
            imgsz:     Target image size.
            augment:   Apply data augmentation.
            cache:     Cache images in RAM.
        """
        self.imgsz = imgsz
        self.augment = augment
        self.use_cache = cache

        # Load config
        with open(data_yaml, "r", encoding="utf-8") as f:
            cfg = yaml.safe_load(f)

        data_root = Path(cfg["path"])
        img_dir = data_root / cfg[split]
        lbl_dir = data_root / cfg[split.replace("images", "labels")]

        self.class_names: Dict[int, str] = cfg.get("names", {})
        self.num_classes: int = cfg.get("nc", len(self.class_names))

        # Collect image paths
        self.image_paths: List[Path] = sorted(
            p for p in img_dir.rglob("*")
            if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
        )

        if not self.image_paths:
            raise FileNotFoundError(f"No images found in {img_dir}")

        log.info(f"YOLODataset [{split}]: {len(self.image_paths)} images, "
                 f"{self.num_classes} classes")

        self.lbl_dir = lbl_dir
        self._cache: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}

        if cache:
            log.info("Caching dataset in RAM…")
            for img_path in self.image_paths:
                self._cache[str(img_path)] = self._load_item(img_path)

    # ------------------------------------------------------------------
    def _load_image(self, img_path: Path) -> np.ndarray:
        """Load image as BGR numpy array [H, W, 3] uint8."""
        img = cv2.imread(str(img_path))
        if img is None:
            raise ValueError(f"Cannot load image: {img_path}")
        return img

    def _load_labels(self, img_path: Path) -> np.ndarray:
        """Load YOLO-format labels. Returns (N, 5) array [cls, xc, yc, w, h]."""
        stem = img_path.stem
        lbl_path = self.lbl_dir / f"{stem}.txt"

        if not lbl_path.exists():
            return np.zeros((0, 5), dtype=np.float32)

        labels = []
        with open(lbl_path, "r") as f:
            for line in f:
                parts = line.strip().split()
                if len(parts) >= 5:
                    labels.append([float(p) for p in parts[:5]])

        if not labels:
            return np.zeros((0, 5), dtype=np.float32)

        return np.array(labels, dtype=np.float32)

    # ------------------------------------------------------------------
    def _load_item(self, img_path: Path) -> Tuple[np.ndarray, np.ndarray]:
        return self._load_image(img_path), self._load_labels(img_path)

    # ------------------------------------------------------------------
    def __len__(self) -> int:
        return len(self.image_paths)

    # ------------------------------------------------------------------
    def __getitem__(self, idx: int) -> Tuple[np.ndarray, np.ndarray, str]:
        """
        Returns:
            image:  np.ndarray [H, W, 3] uint8
            labels: np.ndarray [N, 5] float32 (cls, xc, yc, w, h)
            path:   string identifier
        """
        img_path = self.image_paths[idx]

        if self.use_cache:
            img, labels = self._cache[str(img_path)]
        else:
            img, labels = self._load_item(img_path)

        return img, labels.copy(), str(img_path)


# ------------------------------------------------------------------
def create_dataloader(
    data_yaml: str,
    split: str = "train",
    imgsz: int = 640,
    batch_size: int = 16,
    augment: bool = False,
    workers: int = 4,
):
    """
    Create a PyTorch DataLoader from YOLO dataset config.

    Returns a standard PyTorch DataLoader. Note: collation varies by
    model — Ultralytics models handle their own collation internally
    when using model.train(data=...), so this is for custom training loops.
    """
    from torch.utils.data import DataLoader

    ds = YOLODataset(
        data_yaml=data_yaml,
        split=split,
        imgsz=imgsz,
        augment=augment,
    )

    def collate_fn(batch):
        """Simple collate: returns lists (variable-size labels)."""
        imgs, labels, paths = zip(*batch)
        return list(imgs), list(labels), list(paths)

    return DataLoader(
        ds,
        batch_size=batch_size,
        shuffle=(split == "train"),
        num_workers=workers,
        collate_fn=collate_fn,
        pin_memory=True,
    )
