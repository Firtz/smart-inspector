"""Reusable offline YOLO ONNX inference engine for Smart Inspector System.

Runs local inference via `onnxruntime` (CPUExecutionProvider by default for
Raspberry Pi 5 compatibility) with pure-NumPy NMS post-processing, zero cloud
dependencies, and full compatibility with `InferenceManager` & `ResultNormalizer`.
"""

from __future__ import annotations

import logging
import time
from pathlib import Path
from typing import Any, List, Optional

import numpy as np

from src.execution.execution_config import ModelConfig
from src.inference.inference_engine import (
    BaseInferenceEngine,
    ModelLoadError,
    ModelNotLoadedError,
)
from src.inference.preprocessor import PreprocessedInput
from src.inference.result_normalizer import RawPrediction

logger = logging.getLogger(__name__)


def _compute_iou(box: np.ndarray, boxes: np.ndarray) -> np.ndarray:
    """Compute IoU between a single [x1, y1, x2, y2] box and an array of boxes."""
    x1 = np.maximum(box[0], boxes[:, 0])
    y1 = np.maximum(box[1], boxes[:, 1])
    x2 = np.minimum(box[2], boxes[:, 2])
    y2 = np.minimum(box[3], boxes[:, 3])

    inter_w = np.maximum(0.0, x2 - x1)
    inter_h = np.maximum(0.0, y2 - y1)
    intersection = inter_w * inter_h

    area_box = max(0.0, (box[2] - box[0]) * (box[3] - box[1]))
    area_boxes = np.maximum(0.0, (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1]))
    union = area_box + area_boxes - intersection + 1e-6
    return intersection / union


def _nms_numpy(
    boxes: np.ndarray, scores: np.ndarray, iou_threshold: float
) -> List[int]:
    """Pure-NumPy Non-Maximum Suppression returning kept indices."""
    if len(boxes) == 0:
        return []

    order = scores.argsort()[::-1]
    keep: List[int] = []
    while order.size > 0:
        i = int(order[0])
        keep.append(i)
        if order.size == 1:
            break
        ious = _compute_iou(boxes[i], boxes[order[1:]])
        remaining = np.where(ious <= iou_threshold)[0]
        order = order[remaining + 1]
    return keep


class YoloOnnxInferenceEngine(BaseInferenceEngine):
    """Offline ONNX Runtime engine for YOLO11/YOLOv8 object detection models."""

    def __init__(self, config: ModelConfig, project_root: Optional[Path] = None) -> None:
        super().__init__(config, project_root)
        self._session: Optional[Any] = None
        self._input_name: str = ""

    @property
    def is_mock(self) -> bool:
        return False

    def resolve_weights_path(self) -> Path:
        raw_path = Path(self.config.weights_path)
        if raw_path.is_absolute():
            return raw_path
        return self.project_root / raw_path

    def load(self) -> float:
        t0 = time.perf_counter()
        weights_file = self.resolve_weights_path()
        if not weights_file.exists():
            raise ModelLoadError(
                f"File model ONNX untuk '{self.config.model_id}' tidak ditemukan di: {weights_file}"
            )

        try:
            import onnxruntime as ort  # type: ignore[import-not-found]
        except ImportError as exc:
            raise ModelLoadError(
                "Paket 'onnxruntime' belum terinstal. Instal dengan `pip install onnxruntime`."
            ) from exc

        sess_options = ort.SessionOptions()
        sess_options.intra_op_num_threads = 4
        self._session = ort.InferenceSession(
            str(weights_file),
            sess_options=sess_options,
            providers=["CPUExecutionProvider"],
        )
        self._input_name = self._session.get_inputs()[0].name
        self._is_loaded = True
        self._load_time_ms = (time.perf_counter() - t0) * 1000.0
        logger.info(
            "[ONNX ENGINE] Model '%s' dimuat dari '%s' dalam %.2f ms.",
            self.config.model_id,
            weights_file,
            self._load_time_ms,
        )
        return self._load_time_ms

    def predict(self, preprocessed: PreprocessedInput) -> List[RawPrediction]:
        if not self._is_loaded or self._session is None:
            raise ModelNotLoadedError(
                f"YoloOnnxInferenceEngine untuk '{self.config.model_id}' belum dimuat."
            )

        tensor = preprocessed.tensor.astype(np.float32, copy=False)
        outputs = self._session.run(None, {self._input_name: tensor})
        raw_out = outputs[0]  # Expected YOLO11 shape: (1, 4 + nc, num_boxes)

        if raw_out.ndim != 3 or raw_out.shape[0] != 1:
            raise ValueError(f"Bentuk tensor output ONNX tidak terduga: {raw_out.shape}")

        preds = raw_out[0].T  # -> (num_boxes, 4 + nc)
        num_classes = len(self.config.labels)
        if preds.shape[1] < 4 + num_classes:
            raise ValueError(
                f"Jumlah kolom output ({preds.shape[1]}) tidak cocok dengan {num_classes} label kelas."
            )

        boxes_cxcywh = preds[:, :4]
        class_scores = preds[:, 4 : 4 + num_classes]

        class_ids = np.argmax(class_scores, axis=1)
        confidences = class_scores[np.arange(len(class_scores)), class_ids]

        mask = confidences >= self.config.confidence_threshold
        if not np.any(mask):
            return []

        boxes_cxcywh = boxes_cxcywh[mask]
        confidences = confidences[mask]
        class_ids = class_ids[mask]

        # Scale coordinates from model input dimensions back to original image dimensions
        model_w = float(preprocessed.model_dimensions["width"])
        model_h = float(preprocessed.model_dimensions["height"])
        orig_w = float(preprocessed.original_dimensions["width"])
        orig_h = float(preprocessed.original_dimensions["height"])

        scale_x = orig_w / max(model_w, 1.0)
        scale_y = orig_h / max(model_h, 1.0)

        x_min = np.clip((boxes_cxcywh[:, 0] - boxes_cxcywh[:, 2] / 2.0) * scale_x, 0, orig_w)
        y_min = np.clip((boxes_cxcywh[:, 1] - boxes_cxcywh[:, 3] / 2.0) * scale_y, 0, orig_h)
        x_max = np.clip((boxes_cxcywh[:, 0] + boxes_cxcywh[:, 2] / 2.0) * scale_x, 0, orig_w)
        y_max = np.clip((boxes_cxcywh[:, 1] + boxes_cxcywh[:, 3] / 2.0) * scale_y, 0, orig_h)

        boxes_xyxy = np.stack([x_min, y_min, x_max, y_max], axis=1)

        # Class-aware NMS
        raw_predictions: List[RawPrediction] = []
        for cls_id in np.unique(class_ids):
            cls_mask = class_ids == cls_id
            cls_boxes = boxes_xyxy[cls_mask]
            cls_scores = confidences[cls_mask]
            kept = _nms_numpy(cls_boxes, cls_scores, self.config.iou_threshold)
            label = self.config.labels[int(cls_id)]
            for idx in kept:
                b = cls_boxes[idx]
                raw_predictions.append(
                    RawPrediction(
                        label=label,
                        class_id=int(cls_id),
                        confidence=float(cls_scores[idx]),
                        bounding_box={
                            "x_min": int(round(float(b[0]))),
                            "y_min": int(round(float(b[1]))),
                            "x_max": int(round(float(b[2]))),
                            "y_max": int(round(float(b[3]))),
                        },
                        metadata={"engine": "YoloOnnxInferenceEngine"},
                    )
                )

        return raw_predictions
