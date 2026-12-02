"""Dataset preparation, class distribution audit, and annotation integrity checker.

Validates YOLO-formatted datasets (and converts COCO JSON via `coco_to_yolo.py`
if a split uses `_annotations.coco.json`), reporting per-split image counts,
empty labels, missing label files, invalid bounding boxes, and class balance.
"""

from __future__ import annotations

import argparse
import json
import logging
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List

import yaml

from src.training.coco_to_yolo import convert_coco_to_yolo

logger = logging.getLogger(__name__)

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".ppm"}


def audit_yolo_split(
    split_name: str,
    images_dir: Path,
    labels_dir: Path,
    class_names: List[str],
) -> Dict[str, Any]:
    """Audit one dataset split (`train`, `valid`, or `test`) for integrity and class counts."""
    if not images_dir.exists():
        raise FileNotFoundError(f"Direktori gambar '{split_name}' tidak ditemukan: {images_dir}")

    image_files = sorted(
        p for p in images_dir.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
    )
    num_classes = len(class_names)

    class_counts: Counter[str] = Counter()
    missing_label_files: List[str] = []
    empty_label_files: List[str] = []
    invalid_lines: List[str] = []
    total_boxes = 0

    for img_path in image_files:
        label_path = labels_dir / f"{img_path.stem}.txt"
        if not label_path.exists():
            missing_label_files.append(img_path.name)
            continue

        raw_text = label_path.read_text(encoding="utf-8").strip()
        if not raw_text:
            empty_label_files.append(label_path.name)
            continue

        for line_no, line in enumerate(raw_text.splitlines(), start=1):
            parts = line.strip().split()
            if len(parts) not in (5,) and len(parts) < 5:
                invalid_lines.append(f"{label_path.name}:{line_no} (token={len(parts)})")
                continue

            try:
                cls_id = int(parts[0])
                coords = [float(x) for x in parts[1:5]]
            except ValueError:
                invalid_lines.append(f"{label_path.name}:{line_no} (non-numeric)")
                continue

            if not (0 <= cls_id < num_classes):
                invalid_lines.append(f"{label_path.name}:{line_no} (cls_id={cls_id} out of range)")
                continue

            if any(c < 0.0 or c > 1.0 for c in coords):
                invalid_lines.append(f"{label_path.name}:{line_no} (coords out of [0,1]: {coords})")
                continue

            if coords[2] <= 0.0 or coords[3] <= 0.0:
                invalid_lines.append(f"{label_path.name}:{line_no} (non-positive w/h: {coords[2:]})")
                continue

            class_counts[class_names[cls_id]] += 1
            total_boxes += 1

    # Check orphan label files without corresponding image
    image_stems = {p.stem for p in image_files}
    orphan_labels = []
    if labels_dir.exists():
        orphan_labels = [
            p.name
            for p in labels_dir.iterdir()
            if p.is_file() and p.suffix.lower() == ".txt" and p.stem not in image_stems
        ]

    return {
        "split": split_name,
        "num_images": len(image_files),
        "total_boxes": total_boxes,
        "class_distribution": {name: int(class_counts.get(name, 0)) for name in class_names},
        "missing_label_files_count": len(missing_label_files),
        "empty_label_files_count": len(empty_label_files),
        "orphan_label_files_count": len(orphan_labels),
        "invalid_annotations_count": len(invalid_lines),
        "invalid_annotations_sample": invalid_lines[:10],
    }


def prepare_and_audit_dataset(
    dataset_root: Path,
    output_report_path: Path | None = None,
) -> Dict[str, Any]:
    """Inspect `data.yaml`, convert COCO JSON if needed, and audit all splits."""
    data_yaml_path = dataset_root / "data.yaml"
    if not data_yaml_path.exists():
        raise FileNotFoundError(f"data.yaml tidak ditemukan di: {dataset_root}")

    with data_yaml_path.open("r", encoding="utf-8") as handle:
        data_cfg = yaml.safe_load(handle)

    class_names = [str(n) for n in data_cfg.get("names", [])]
    if not class_names:
        raise ValueError("Daftar 'names' pada data.yaml kosong.")

    splits_map = {
        "train": dataset_root / "train",
        "valid": dataset_root / "valid",
        "test": dataset_root / "test",
    }

    split_reports: Dict[str, Any] = {}
    total_images = 0
    total_boxes = 0
    combined_dist: Counter[str] = Counter()

    for split_name, split_dir in splits_map.items():
        if not split_dir.exists():
            continue

        images_dir = split_dir / "images" if (split_dir / "images").exists() else split_dir
        labels_dir = split_dir / "labels"
        coco_json = split_dir / "_annotations.coco.json"

        if coco_json.exists() and not labels_dir.exists():
            logger.info("Menemukan anotasi COCO di %s; mengonversi ke format YOLO...", coco_json)
            mapping = {name: idx for idx, name in enumerate(class_names)}
            convert_coco_to_yolo(
                coco_json_path=coco_json,
                output_labels_dir=labels_dir,
                class_mapping=mapping,
                strict_classes=True,
            )

        report = audit_yolo_split(
            split_name=split_name,
            images_dir=images_dir,
            labels_dir=labels_dir,
            class_names=class_names,
        )
        split_reports[split_name] = report
        total_images += report["num_images"]
        total_boxes += report["total_boxes"]
        for cls_name, cnt in report["class_distribution"].items():
            combined_dist[cls_name] += cnt

    full_report = {
        "dataset_root": str(dataset_root),
        "num_classes": len(class_names),
        "class_names": class_names,
        "total_images": total_images,
        "total_boxes": total_boxes,
        "combined_class_distribution": {
            name: int(combined_dist.get(name, 0)) for name in class_names
        },
        "splits": split_reports,
    }

    if output_report_path is not None:
        output_report_path.parent.mkdir(parents=True, exist_ok=True)
        output_report_path.write_text(
            json.dumps(full_report, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        logger.info("Laporan audit dataset disimpan ke: %s", output_report_path)

    return full_report


def main() -> int:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
    )
    parser = argparse.ArgumentParser(description="Audit dan persiapan dataset YOLO Smart Inspector")
    parser.add_argument(
        "--dataset-dir",
        type=Path,
        default=Path("models/train/datasets"),
        help="Path direktori root dataset (berisi data.yaml)",
    )
    parser.add_argument(
        "--output-report",
        type=Path,
        default=Path("models/train/dataset_audit.json"),
        help="Path output laporan audit JSON",
    )
    args = parser.parse_args()

    report = prepare_and_audit_dataset(
        dataset_root=args.dataset_dir.resolve(),
        output_report_path=args.output_report.resolve(),
    )
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
