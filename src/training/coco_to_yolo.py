"""COCO JSON to YOLO bounding-box format converter.

Converts standard COCO `instances_*.json` or `_annotations.coco.json` files
into normalized YOLO `.txt` label files (`class_id x_center y_center w h`).
Requires explicit `class_mapping` so incompatible class definitions are never
merged silently.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Dict, List, Optional

logger = logging.getLogger(__name__)


def convert_coco_to_yolo(
    coco_json_path: Path,
    output_labels_dir: Path,
    class_mapping: Optional[Dict[str, int]] = None,
    strict_classes: bool = True,
) -> Dict[str, int]:
    """Convert a COCO annotation JSON file into per-image YOLO `.txt` label files.

    Args:
        coco_json_path: Path to COCO JSON file.
        output_labels_dir: Directory where `<image_stem>.txt` files will be written.
        class_mapping: Optional mapping from COCO category name -> target YOLO class_id.
            If None, uses sorted category IDs mapped 0..N-1.
        strict_classes: If True, raises ValueError when an annotation references a
            category name not present in `class_mapping`.

    Returns:
        Summary statistics dictionary (`images_processed`, `boxes_written`, `skipped_boxes`).
    """
    if not coco_json_path.exists():
        raise FileNotFoundError(f"File COCO JSON tidak ditemukan: {coco_json_path}")

    with coco_json_path.open("r", encoding="utf-8") as handle:
        coco_data = json.load(handle)

    categories = coco_data.get("categories", [])
    images = coco_data.get("images", [])
    annotations = coco_data.get("annotations", [])

    cat_id_to_name: Dict[int, str] = {
        int(cat["id"]): str(cat["name"]) for cat in categories
    }

    if class_mapping is None:
        sorted_names = [cat_id_to_name[cid] for cid in sorted(cat_id_to_name.keys())]
        resolved_mapping = {name: idx for idx, name in enumerate(sorted_names)}
    else:
        resolved_mapping = dict(class_mapping)

    image_info: Dict[int, dict] = {int(img["id"]): img for img in images}
    per_image_lines: Dict[int, List[str]] = {img_id: [] for img_id in image_info}

    boxes_written = 0
    skipped_boxes = 0

    for ann in annotations:
        img_id = int(ann["image_id"])
        if img_id not in image_info:
            skipped_boxes += 1
            continue

        cat_id = int(ann["category_id"])
        cat_name = cat_id_to_name.get(cat_id, "")
        if cat_name not in resolved_mapping:
            if strict_classes:
                raise ValueError(
                    f"Kategori COCO '{cat_name}' (id={cat_id}) tidak ada di class_mapping: {list(resolved_mapping.keys())}"
                )
            skipped_boxes += 1
            continue

        bbox = ann.get("bbox")
        if not bbox or len(bbox) != 4:
            skipped_boxes += 1
            continue

        img_meta = image_info[img_id]
        img_w = float(img_meta["width"])
        img_h = float(img_meta["height"])
        if img_w <= 0 or img_h <= 0:
            skipped_boxes += 1
            continue

        # COCO bbox is [x_min, y_min, width, height] in pixels
        x_min, y_min, box_w, box_h = [float(v) for v in bbox]
        if box_w <= 0 or box_h <= 0:
            skipped_boxes += 1
            continue

        x_center = max(0.0, min(1.0, (x_min + box_w / 2.0) / img_w))
        y_center = max(0.0, min(1.0, (y_min + box_h / 2.0) / img_h))
        norm_w = max(0.0, min(1.0, box_w / img_w))
        norm_h = max(0.0, min(1.0, box_h / img_h))

        target_cls = resolved_mapping[cat_name]
        per_image_lines[img_id].append(
            f"{target_cls} {x_center:.6f} {y_center:.6f} {norm_w:.6f} {norm_h:.6f}"
        )
        boxes_written += 1

    output_labels_dir.mkdir(parents=True, exist_ok=True)
    for img_id, img_meta in image_info.items():
        stem = Path(str(img_meta["file_name"])).stem
        out_txt = output_labels_dir / f"{stem}.txt"
        lines = per_image_lines.get(img_id, [])
        out_txt.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")

    summary = {
        "images_processed": len(image_info),
        "boxes_written": boxes_written,
        "skipped_boxes": skipped_boxes,
    }
    logger.info("Konversi COCO -> YOLO selesai (%s): %s", coco_json_path.name, summary)
    return summary
