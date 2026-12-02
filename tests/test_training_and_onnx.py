"""Unit tests for dataset preparation, COCO-to-YOLO conversion, and ONNX engine."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from src.execution.execution_config import ModelConfig, ModelInputSpec
from src.inference.inference_engine import ModelLoadError
from src.inference.yolo_onnx_engine import YoloOnnxInferenceEngine, _nms_numpy
from src.training.coco_to_yolo import convert_coco_to_yolo


class TestTrainingAndOnnxComponents(unittest.TestCase):
    """Verify COCO->YOLO converter, NMS helper, and ONNX engine error handling."""

    def test_coco_to_yolo_conversion_and_strict_mapping(self) -> None:
        coco_sample = {
            "images": [{"id": 1, "file_name": "palm_01.jpg", "width": 640, "height": 640}],
            "categories": [
                {"id": 10, "name": "ffb"},
                {"id": 20, "name": "trunk"},
            ],
            "annotations": [
                {"id": 1, "image_id": 1, "category_id": 10, "bbox": [100, 100, 200, 200]},
                {"id": 2, "image_id": 1, "category_id": 20, "bbox": [320, 0, 160, 640]},
            ],
        }
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            coco_path = tmp / "coco.json"
            labels_dir = tmp / "labels"
            coco_path.write_text(json.dumps(coco_sample), encoding="utf-8")

            summary = convert_coco_to_yolo(
                coco_json_path=coco_path,
                output_labels_dir=labels_dir,
                class_mapping={"ffb": 0, "trunk": 3},
                strict_classes=True,
            )
            self.assertEqual(summary["images_processed"], 1)
            self.assertEqual(summary["boxes_written"], 2)

            txt_content = (labels_dir / "palm_01.txt").read_text(encoding="utf-8").strip().splitlines()
            self.assertEqual(len(txt_content), 2)
            self.assertTrue(txt_content[0].startswith("0 0.312500 0.312500 0.312500 0.312500"))
            self.assertTrue(txt_content[1].startswith("3 0.625000 0.500000 0.250000 1.000000"))

            # Strict mode must reject unmapped category
            with self.assertRaises(ValueError):
                convert_coco_to_yolo(
                    coco_json_path=coco_path,
                    output_labels_dir=labels_dir,
                    class_mapping={"ffb": 0},
                    strict_classes=True,
                )

    def test_nms_numpy_suppresses_overlapping_box(self) -> None:
        boxes = np.array(
            [
                [100.0, 100.0, 200.0, 200.0],
                [105.0, 105.0, 205.0, 205.0],
                [400.0, 400.0, 500.0, 500.0],
            ],
            dtype=np.float32,
        )
        scores = np.array([0.9, 0.75, 0.85], dtype=np.float32)
        kept = _nms_numpy(boxes, scores, iou_threshold=0.45)
        self.assertEqual(kept, [0, 2])

    def test_onnx_engine_raises_on_missing_file(self) -> None:
        cfg = ModelConfig(
            model_id="palm_parts_detector",
            name="Palm Parts Detector",
            task_type="palm_parts_detection",
            output_type="object_detection",
            enabled=True,
            is_placeholder=False,
            framework="onnx",
            weights_path="models/palm_parts/non_existent.onnx",
            input_spec=ModelInputSpec(width=640, height=640, channels=3),
            labels=["ffb", "flower", "frond", "trunk"],
        )
        engine = YoloOnnxInferenceEngine(cfg, project_root=Path(__file__).resolve().parents[1])
        with self.assertRaises(ModelLoadError):
            engine.load()


if __name__ == "__main__":
    unittest.main()
