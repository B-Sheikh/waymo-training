"""Convert Waymo v2 Parquet files into YOLO images/labels and lane image/mask pairs."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pandas as pd
import yaml

from ..config import Config
from ..utils import CAMERA_IDS, ensure_dir, get_logger

log = get_logger(__name__)
KEYS = ["key.segment_context_name", "key.frame_timestamp_micros", "key.camera_name"]


def _column(frame: pd.DataFrame, suffix: str) -> str:
    matches = [name for name in frame.columns if name == suffix or name.endswith(suffix)]
    if not matches:
        raise KeyError(f"Required parquet column ending in {suffix!r} was not found. Columns: {list(frame.columns)}")
    return matches[0]


def _key(row: Any) -> tuple[str, int, int]:
    return (str(row[KEYS[0]]), int(row[KEYS[1]]), int(row[KEYS[2]]))


def _filename(key: tuple[str, int, int]) -> str:
    segment, timestamp, camera = key
    safe_segment = "".join(ch if ch.isalnum() or ch in "-_" else "_" for ch in segment)
    return f"{safe_segment}_{timestamp}_{camera}"


def _decode_image(data: bytes) -> np.ndarray:
    image = cv2.imdecode(np.frombuffer(data, dtype=np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError("Could not decode a camera_image JPEG from the parquet file")
    return image


def _write_manifest(path: Path, data: dict) -> None:
    ensure_dir(path.parent)
    path.write_text(json.dumps(data, indent=2), encoding="utf-8")


def preprocess_detection(cfg: Config) -> dict[str, dict[str, int]]:
    raw_root = cfg.path("paths.raw_dir")
    root = ensure_dir(cfg.path("paths.yolo_dir"))
    class_map = {int(k): str(v) for k, v in cfg.detection.classes.to_dict().items()}
    names = {index: name for index, name in enumerate(class_map.values())}
    type_to_index = {class_id: index for index, class_id in enumerate(class_map)}
    cameras = set(CAMERA_IDS[name.upper()] for name in cfg.dataset.cameras)
    stats: dict[str, dict[str, int]] = {}

    for split_key, split_folder in cfg.dataset.splits.items():
        image_dir = ensure_dir(root / "images" / ("train" if split_key == "train" else "val"))
        label_dir = ensure_dir(root / "labels" / ("train" if split_key == "train" else "val"))
        count = 0
        image_files = sorted((raw_root / str(split_folder) / "camera_image").glob("*.parquet"))
        if not image_files:
            raise FileNotFoundError(f"No camera_image parquet files found for split {split_folder}")
        for image_path in image_files:
            # Detection and lane use different labeled segment sets. Skip image-only
            # segments here; the lane preprocessor may use those same segments.
            box_path = raw_root / str(split_folder) / "camera_box" / image_path.name
            if not box_path.exists():
                continue
            images = pd.read_parquet(image_path)
            boxes = pd.read_parquet(box_path)
            image_col = _column(images, ".image")
            type_col = _column(boxes, ".type")
            cx_col = _column(boxes, ".box.center.x")
            cy_col = _column(boxes, ".box.center.y")
            width_col = _column(boxes, ".box.size.x")
            height_col = _column(boxes, ".box.size.y")
            box_groups = {key: group for key, group in boxes.groupby(KEYS, sort=False)}

            for _, row in images.iterrows():
                key = _key(row)
                if key[2] not in cameras:
                    continue
                group = box_groups.get(key)
                if group is None and bool(cfg.dataset.preprocess.detection.require_labels):
                    continue
                image = _decode_image(row[image_col])
                height, width = image.shape[:2]
                lines: list[str] = []
                if group is not None:
                    for _, box in group.iterrows():
                        class_id = int(box[type_col])
                        if class_id not in type_to_index:
                            continue
                        cx, cy = float(box[cx_col]), float(box[cy_col])
                        bw, bh = float(box[width_col]), float(box[height_col])
                        if bw < float(cfg.dataset.preprocess.detection.min_box_px) or bh < float(
                            cfg.dataset.preprocess.detection.min_box_px
                        ):
                            continue
                        x1, x2 = max(0.0, cx - bw / 2), min(float(width), cx + bw / 2)
                        y1, y2 = max(0.0, cy - bh / 2), min(float(height), cy + bh / 2)
                        if x2 <= x1 or y2 <= y1:
                            continue
                        lines.append(
                            f"{type_to_index[class_id]} {(x1 + x2) / (2 * width):.6f} "
                            f"{(y1 + y2) / (2 * height):.6f} {(x2 - x1) / width:.6f} "
                            f"{(y2 - y1) / height:.6f}"
                        )
                if not lines and bool(cfg.dataset.preprocess.detection.require_labels):
                    continue
                stem = _filename(key)
                if not cv2.imwrite(str(image_dir / f"{stem}.jpg"), image):
                    raise OSError(f"Could not write image {image_dir / f'{stem}.jpg'}")
                (label_dir / f"{stem}.txt").write_text(
                    "\n".join(lines) + ("\n" if lines else ""), encoding="utf-8"
                )
                count += 1
        stats[split_key] = {"images": count}

    dataset_yaml = {
        "path": str(root.resolve()),
        "train": "images/train",
        "val": "images/val",
        "names": names,
    }
    (root / "data.yaml").write_text(yaml.safe_dump(dataset_yaml, sort_keys=False), encoding="utf-8")
    _write_manifest(root / "manifest.json", {"task": "detection", "splits": stats, "classes": names})
    return stats


def preprocess_lane(cfg: Config) -> dict[str, dict[str, int]]:
    raw_root = cfg.path("paths.raw_dir")
    root = ensure_dir(cfg.path("paths.lane_dir"))
    classes = {int(value) for value in cfg.lane.semantic_classes}
    min_fraction = float(cfg.dataset.preprocess.lane.min_lane_fraction)
    cameras = set(CAMERA_IDS[name.upper()] for name in cfg.dataset.cameras)
    stats: dict[str, dict[str, int]] = {}

    for split_key, split_folder in cfg.dataset.splits.items():
        split_dir = "train" if split_key == "train" else "val"
        image_dir = ensure_dir(root / split_dir / "images")
        mask_dir = ensure_dir(root / split_dir / "masks")
        count = 0
        image_files = sorted((raw_root / str(split_folder) / "camera_image").glob("*.parquet"))
        if not image_files:
            raise FileNotFoundError(f"No camera_image parquet files found for split {split_folder}")
        for image_path in image_files:
            seg_path = raw_root / str(split_folder) / "camera_segmentation" / image_path.name
            if not seg_path.exists():
                continue
            images = pd.read_parquet(image_path)
            seg = pd.read_parquet(seg_path)
            image_col = _column(images, ".image")
            label_col = _column(seg, ".panoptic_label")
            divisor_col = _column(seg, ".panoptic_label_divisor")
            seg_groups = {key: group for key, group in seg.groupby(KEYS, sort=False)}

            for _, row in images.iterrows():
                key = _key(row)
                if key[2] not in cameras:
                    continue
                group = seg_groups.get(key)
                if group is None or group.empty:
                    continue
                image = _decode_image(row[image_col])
                label_bytes = group.iloc[0][label_col]
                encoded = cv2.imdecode(np.frombuffer(label_bytes, dtype=np.uint8), cv2.IMREAD_UNCHANGED)
                if encoded is None:
                    raise ValueError(f"Could not decode panoptic segmentation label for {_filename(key)}")
                divisor = int(group.iloc[0][divisor_col])
                if divisor <= 0:
                    raise ValueError(f"Invalid panoptic_label_divisor {divisor} for {_filename(key)}")
                semantic = encoded.astype(np.uint32) // divisor
                mask = np.isin(semantic, list(classes)).astype(np.uint8) * 255
                if mask.shape[:2] != image.shape[:2]:
                    raise ValueError(f"Image and segmentation size differ for {_filename(key)}")
                if float(np.mean(mask > 0)) < min_fraction:
                    continue
                stem = _filename(key)
                if not cv2.imwrite(str(image_dir / f"{stem}.jpg"), image):
                    raise OSError(f"Could not write image {image_dir / f'{stem}.jpg'}")
                if not cv2.imwrite(str(mask_dir / f"{stem}.png"), mask):
                    raise OSError(f"Could not write mask {mask_dir / f'{stem}.png'}")
                count += 1
        stats[split_key] = {"pairs": count}

    _write_manifest(root / "manifest.json", {"task": "lane", "splits": stats, "semantic_classes": sorted(classes)})
    return stats


def run_preprocess(cfg: Config) -> dict[str, dict[str, dict[str, int]]]:
    """Create processed datasets for enabled tasks and report per-split counts."""
    from ..utils import enabled_tasks

    tasks = enabled_tasks(cfg)
    results: dict[str, dict[str, dict[str, int]]] = {}
    if tasks["detection"]:
        log.info("Preprocessing detection images and boxes")
        results["detection"] = preprocess_detection(cfg)
    if tasks["lane"]:
        log.info("Preprocessing lane images and segmentation masks")
        results["lane"] = preprocess_lane(cfg)
    return results
