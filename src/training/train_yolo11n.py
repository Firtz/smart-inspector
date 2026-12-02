"""YOLO11n baseline training, evaluation (val & test), metadata logging, and ONNX export.

Designed for NVIDIA RTX 3050 Ti Laptop GPU (4 GB VRAM) using small batch size
and mixed precision (AMP), producing `best.pt`, `best.onnx`, and `training_metadata.json`.
"""

from __future__ import annotations

import argparse
import json
import logging
import shutil
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict

import torch
import yaml
from ultralytics import YOLO

from src.training.dataset_prep import prepare_and_audit_dataset

logger = logging.getLogger(__name__)


def _extract_metrics_dict(val_results: Any) -> Dict[str, Any]:
    """Extract standard detection metrics from an Ultralytics DetMetrics object."""
    box = val_results.box
    names = val_results.names
    per_class = {}
    if hasattr(box, "ap50") and box.ap50 is not None:
        for idx, ap50 in enumerate(box.ap50):
            cls_name = names.get(idx, str(idx)) if isinstance(names, dict) else str(idx)
            per_class[cls_name] = {
                "ap50": round(float(ap50), 4),
                "ap50_95": round(float(box.maps[idx]), 4) if hasattr(box, "maps") else None,
            }

    return {
        "precision": round(float(box.mp), 4) if hasattr(box, "mp") else None,
        "recall": round(float(box.mr), 4) if hasattr(box, "mr") else None,
        "mAP50": round(float(box.map50), 4) if hasattr(box, "map50") else None,
        "mAP50_95": round(float(box.map), 4) if hasattr(box, "map") else None,
        "per_class": per_class,
    }


def train_and_export(
    dataset_dir: Path,
    output_dir: Path,
    base_weights: str = "yolo11n.pt",
    epochs: int = 50,
    batch: int = 8,
    imgsz: int = 640,
    patience: int = 15,
    workers: int = 4,
    opset: int = 12,
) -> Dict[str, Any]:
    """Audit dataset, train YOLO11n on GPU, evaluate val/test, and export ONNX."""
    dataset_dir = dataset_dir.resolve()
    output_dir = output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    # 1. Audit dataset integrity before training
    audit_path = output_dir / "dataset_audit.json"
    audit_report = prepare_and_audit_dataset(
        dataset_root=dataset_dir,
        output_report_path=audit_path,
    )

    # 2. Check hardware & CUDA availability
    cuda_available = torch.cuda.is_available()
    device: str | int = 0 if cuda_available else "cpu"
    gpu_name = torch.cuda.get_device_name(0) if cuda_available else "CPU"
    vram_mb = (
        round(torch.cuda.get_device_properties(0).total_memory / (1024 * 1024), 1)
        if cuda_available
        else 0.0
    )
    logger.info(
        "Training hardware: cuda=%s, device=%s, gpu=%s (%.1f MB VRAM)",
        cuda_available,
        device,
        gpu_name,
        vram_mb,
    )

    # 3. Resolve data.yaml with absolute paths so Ultralytics finds splits reliably
    raw_yaml = yaml.safe_load((dataset_dir / "data.yaml").read_text(encoding="utf-8"))
    resolved_yaml_path = output_dir / "data_resolved.yaml"
    resolved_cfg = {
        "path": str(dataset_dir),
        "train": "train/images",
        "val": "valid/images",
        "test": "test/images",
        "nc": int(raw_yaml["nc"]),
        "names": list(raw_yaml["names"]),
    }
    resolved_yaml_path.write_text(
        yaml.safe_dump(resolved_cfg, sort_keys=False), encoding="utf-8"
    )

    # 4. Train YOLO11n baseline
    model = YOLO(base_weights)
    run_project = output_dir / "runs"
    run_name = "yolo11n_palm_baseline"

    logger.info(
        "Memulai training %s: epochs=%d, batch=%d, imgsz=%d, amp=True",
        base_weights,
        epochs,
        batch,
        imgsz,
    )
    model.train(
        data=str(resolved_yaml_path),
        epochs=epochs,
        batch=batch,
        imgsz=imgsz,
        patience=patience,
        workers=workers,
        device=device,
        amp=True,
        cache=False,
        project=str(run_project),
        name=run_name,
        exist_ok=True,
    )

    best_pt_src = run_project / run_name / "weights" / "best.pt"
    if not best_pt_src.exists():
        raise FileNotFoundError(f"Training selesai tetapi best.pt tidak ditemukan di: {best_pt_src}")

    best_pt_dst = output_dir / "best.pt"
    shutil.copy2(best_pt_src, best_pt_dst)
    logger.info("best.pt disalin ke: %s", best_pt_dst)

    # 5. Evaluate best.pt on validation and test sets
    best_model = YOLO(str(best_pt_dst))
    val_metrics_raw = best_model.val(
        data=str(resolved_yaml_path), split="val", imgsz=imgsz, batch=batch, device=device
    )
    test_metrics_raw = best_model.val(
        data=str(resolved_yaml_path), split="test", imgsz=imgsz, batch=batch, device=device
    )

    val_metrics = _extract_metrics_dict(val_metrics_raw)
    test_metrics = _extract_metrics_dict(test_metrics_raw)

    # 6. Export to ONNX for Raspberry Pi 5 CPU deployment
    exported_onnx_path = Path(
        best_model.export(
            format="onnx",
            imgsz=imgsz,
            opset=opset,
            simplify=True,
            dynamic=False,
            half=False,
        )
    )
    best_onnx_dst = output_dir / "best.onnx"
    if exported_onnx_path.resolve() != best_onnx_dst.resolve():
        shutil.copy2(exported_onnx_path, best_onnx_dst)

    logger.info("Model ONNX diekspor ke: %s", best_onnx_dst)

    metadata = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "base_weights": base_weights,
        "artifacts": {
            "best_pt": str(best_pt_dst),
            "best_onnx": str(best_onnx_dst),
            "best_pt_size_mb": round(best_pt_dst.stat().st_size / (1024 * 1024), 3),
            "best_onnx_size_mb": round(best_onnx_dst.stat().st_size / (1024 * 1024), 3),
        },
        "hardware": {
            "cuda_available": cuda_available,
            "gpu_name": gpu_name,
            "vram_total_mb": vram_mb,
        },
        "hyperparameters": {
            "epochs": epochs,
            "batch": batch,
            "imgsz": imgsz,
            "patience": patience,
            "workers": workers,
            "amp": True,
            "onnx_opset": opset,
        },
        "classes": resolved_cfg["names"],
        "dataset_audit_summary": {
            "total_images": audit_report["total_images"],
            "total_boxes": audit_report["total_boxes"],
            "combined_class_distribution": audit_report["combined_class_distribution"],
        },
        "evaluation": {
            "validation": val_metrics,
            "test": test_metrics,
        },
    }

    metadata_path = output_dir / "training_metadata.json"
    metadata_path.write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    logger.info("Metadata training disimpan ke: %s", metadata_path)
    return metadata


def main() -> int:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
    )
    parser = argparse.ArgumentParser(description="Train YOLO11n baseline and export ONNX")
    parser.add_argument("--dataset-dir", type=Path, default=Path("models/train/datasets"))
    parser.add_argument("--output-dir", type=Path, default=Path("models/palm_parts"))
    parser.add_argument("--base-weights", type=str, default="yolo11n.pt")
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--patience", type=int, default=15)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--opset", type=int, default=12)
    args = parser.parse_args()

    metadata = train_and_export(
        dataset_dir=args.dataset_dir,
        output_dir=args.output_dir,
        base_weights=args.base_weights,
        epochs=args.epochs,
        batch=args.batch,
        imgsz=args.imgsz,
        patience=args.patience,
        workers=args.workers,
        opset=args.opset,
    )
    print(json.dumps(metadata, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
