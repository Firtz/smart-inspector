"""Live Camera Detection Runner for Raspberry Pi 5 & Laptop.

Features:
1. Live terminal telemetry logging (latency ms, FPS, detections).
2. Desktop GUI Window display (`--gui` via cv2.imshow) on VNC / HDMI desktop.
3. Built-in Local Web Video Stream (`--web` via browser on port 8080).
4. Optional ROS 2 publishing (`--ros2`).
5. Optional saving of detected frames (`--save-dir`).
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Dict, List, Optional, Tuple

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.execution.execution_config import ModelConfig, ModelInputSpec
from src.inference.preprocessor import StandardImagePreprocessor
from src.inference.result_normalizer import ResultNormalizer
from src.inference.yolo_onnx_engine import YoloOnnxInferenceEngine
from src.ros2.publisher import InferenceResultPublisher, is_ros2_available

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-8s | %(message)s",
)
logger = logging.getLogger("live_camera")

# Palette BGR colors for classes: ffb (green), flower (yellow), frond (cyan), trunk (orange)
CLASS_COLORS: Dict[str, Tuple[int, int, int]] = {
    "ffb": (0, 220, 0),         # Hijau cerah
    "flower": (0, 230, 255),    # Kuning
    "frond": (255, 200, 0),     # Cyan / Biru langit
    "trunk": (0, 140, 255),     # Oranye
}
DEFAULT_COLOR: Tuple[int, int, int] = (0, 255, 0)

# Global buffer and lock for lightweight Web Streamer
latest_frame_lock = threading.Lock()
latest_jpeg_bytes: Optional[bytes] = None
is_running = True


class MJPEGStreamHandler(BaseHTTPRequestHandler):
    """Zero-dependency HTTP server delivering live MJPEG video stream to browsers."""

    def log_message(self, format: str, *args: object) -> None:
        # Suppress noisy HTTP access logs in terminal
        return

    def do_GET(self) -> None:
        global latest_jpeg_bytes, is_running
        if self.path in ("/", "/index.html"):
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.end_headers()
            html = """<!DOCTYPE html>
<html>
<head>
    <title>Smart Inspector - Live Video Stream</title>
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <style>
        body { background: #121212; color: #f0f0f0; font-family: system-ui, sans-serif; text-align: center; margin: 0; padding: 20px; }
        h1 { margin-bottom: 5px; font-size: 1.5rem; color: #4ade80; }
        p { color: #9ca3af; margin-top: 0; font-size: 0.9rem; }
        .stream-box { display: inline-block; border: 2px solid #333; border-radius: 10px; overflow: hidden; box-shadow: 0 4px 20px rgba(0,0,0,0.6); max-width: 95%; }
        img { width: 100%; height: auto; display: block; }
    </style>
</head>
<body>
    <h1>Smart Inspector — Live Camera Stream (RPi 5)</h1>
    <p>Deteksi Multi-Objek Kelapa Sawit (FFB, Flower, Frond, Trunk) via YOLO11n ONNX</p>
    <div class="stream-box">
        <img src="/stream.mjpg" alt="Live Stream Kamera" />
    </div>
</body>
</html>"""
            self.wfile.write(html.encode("utf-8"))

        elif self.path == "/stream.mjpg":
            self.send_response(200)
            self.send_header("Age", "0")
            self.send_header("Cache-Control", "no-cache, private, no-store, must-revalidate")
            self.send_header("Pragma", "no-cache")
            self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=FRAME")
            self.end_headers()
            try:
                while is_running:
                    with latest_frame_lock:
                        frame_bytes = latest_jpeg_bytes
                    if frame_bytes is None:
                        time.sleep(0.03)
                        continue

                    self.wfile.write(b"--FRAME\r\n")
                    self.wfile.write(b"Content-Type: image/jpeg\r\n")
                    self.wfile.write(f"Content-Length: {len(frame_bytes)}\r\n\r\n".encode("ascii"))
                    self.wfile.write(frame_bytes)
                    self.wfile.write(b"\r\n")
                    time.sleep(0.04)  # ~25 FPS max stream output
            except (BrokenPipeError, ConnectionResetError):
                pass
        else:
            self.send_error(404)


def start_web_server(host: str, port: int) -> ThreadingHTTPServer:
    server = ThreadingHTTPServer((host, port), MJPEGStreamHandler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return server


def draw_bounding_boxes(
    frame_bgr: any,
    predictions: List[any],
    fps: float,
    inf_ms: float,
) -> any:
    """Draw class-colored bounding boxes and a status banner on the frame."""
    import cv2

    h, w = frame_bgr.shape[:2]

    # Draw semi-transparent top telemetry banner
    banner = frame_bgr.copy()
    cv2.rectangle(banner, (0, 0), (w, 36), (20, 20, 20), -1)
    cv2.addWeighted(banner, 0.75, frame_bgr, 0.25, 0, frame_bgr)

    det_text = f"FPS: {fps:4.1f} | Inf CPU: {inf_ms:5.1f} ms | Objek: {len(predictions)}"
    cv2.putText(
        frame_bgr,
        det_text,
        (10, 24),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        (255, 255, 255),
        2,
        cv2.LINE_AA,
    )

    for p in predictions:
        if not p.bounding_box:
            continue
        bbox = p.bounding_box
        x1, y1 = int(bbox["x_min"]), int(bbox["y_min"])
        x2, y2 = int(bbox["x_max"]), int(bbox["y_max"])
        color = CLASS_COLORS.get(p.label.lower(), DEFAULT_COLOR)

        # Draw box
        cv2.rectangle(frame_bgr, (x1, y1), (x2, y2), color, 2)

        # Draw filled label background tag
        label_str = f"{p.label} {p.confidence * 100:.0f}%"
        (text_w, text_h), baseline = cv2.getTextSize(
            label_str, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1
        )
        tag_y1 = max(0, y1 - text_h - 6)
        tag_y2 = y1
        cv2.rectangle(
            frame_bgr,
            (x1, tag_y1),
            (x1 + text_w + 6, tag_y2),
            color,
            -1,
        )
        cv2.putText(
            frame_bgr,
            label_str,
            (x1 + 3, tag_y2 - 3),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (0, 0, 0),
            1,
            cv2.LINE_AA,
        )

    return frame_bgr


def parse_args() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Smart Inspector - Live Camera Object Detection (Raspberry Pi 5 / PC)"
    )
    parser.add_argument(
        "--camera-id",
        type=int,
        default=0,
        help="ID perangkat kamera V4L2 (/dev/videoX). Default: 0",
    )
    parser.add_argument(
        "--weights",
        type=str,
        default="models/palm_parts/best.onnx",
        help="Path ke file model ONNX (default: models/palm_parts/best.onnx)",
    )
    parser.add_argument(
        "--conf",
        type=float,
        default=0.30,
        help="Ambang batas keyakinan (confidence threshold). Default: 0.30",
    )
    parser.add_argument(
        "--iou",
        type=float,
        default=0.45,
        help="Ambang batas IoU NMS. Default: 0.45",
    )
    parser.add_argument(
        "--width",
        type=int,
        default=640,
        help="Resolusi lebar tangkapan kamera. Default: 640",
    )
    parser.add_argument(
        "--height",
        type=int,
        default=480,
        help="Resolusi tinggi tangkapan kamera. Default: 480",
    )
    parser.add_argument(
        "--gui",
        action="store_true",
        help="Buka jendela visualisasi GUI langsung di desktop/VNC (cv2.imshow)",
    )
    parser.add_argument(
        "--web",
        action="store_true",
        help="Aktifkan server web streaming video live (bisa dibuka di browser port 8080)",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=8080,
        help="Port HTTP untuk server web streaming (--web). Default: 8080",
    )
    parser.add_argument(
        "--ros2",
        action="store_true",
        help="Aktifkan publikasi hasil deteksi ke topik ROS 2 (/smart_inspector/inference/results)",
    )
    parser.add_argument(
        "--save-dir",
        type=str,
        default=None,
        help="Folder opsional untuk menyimpan citra hasil deteksi (contoh: outputs/detections)",
    )
    return parser


def main() -> int:
    global latest_jpeg_bytes, is_running
    parser = parse_args()
    args = parser.parse_args()

    try:
        import cv2
    except ImportError:
        logger.error(
            "Library 'cv2' (OpenCV) belum terpasang!\n"
            "Silakan pasang dengan menjalankan:\n"
            "    pip install opencv-python-headless\n"
        )
        return 1

    weights_path = Path(args.weights)
    if not weights_path.is_absolute():
        weights_path = PROJECT_ROOT / weights_path

    if not weights_path.exists():
        logger.error(
            "File bobot model ONNX tidak ditemukan di: %s\n"
            "Pastikan Anda telah menyalin file 'best.onnx' ke folder tersebut.",
            weights_path,
        )
        return 1

    # Inisialisasi Konfigurasi & Engine ONNX
    cfg = ModelConfig(
        model_id="palm_parts_detector",
        name="Oil Palm 4-Class Detector (YOLO11n ONNX)",
        task_type="palm_parts_detection",
        output_type="object_detection",
        enabled=True,
        is_placeholder=False,
        framework="onnx",
        weights_path=str(weights_path),
        input_spec=ModelInputSpec(
            width=640,
            height=640,
            channels=3,
            color_format="RGB",
            scale="0_to_1",
        ),
        confidence_threshold=args.conf,
        iou_threshold=args.iou,
        labels=["ffb", "flower", "frond", "trunk"],
    )

    logger.info("Memuat model ONNX ke CPU (%s)...", weights_path.name)
    engine = YoloOnnxInferenceEngine(cfg, project_root=PROJECT_ROOT)
    load_ms = engine.load()
    logger.info("Model berhasil dimuat dalam %.2f ms.", load_ms)

    preprocessor = StandardImagePreprocessor()
    normalizer = ResultNormalizer()

    # Setup ROS 2 jika diminta
    publisher: Optional[InferenceResultPublisher] = None
    if args.ros2:
        use_mock = not is_ros2_available()
        publisher = InferenceResultPublisher(
            node_name="smart_inspector_live_camera",
            topic_name="/smart_inspector/inference/results",
            use_mock=use_mock,
        )
        logger.info("ROS 2 Publisher aktif pada topik '/smart_inspector/inference/results'")

    # Setup Web Streaming Server jika diminta
    web_server = None
    if args.web:
        web_server = start_web_server(host="0.0.0.0", port=args.port)
        logger.info(
            "=== WEB STREAM AKTIF ===\n"
            "Buka browser di laptop atau di VNC pada: http://<IP_RASPBERRY_PI>:%d\n"
            "Atau lokal di RPi: http://localhost:%d\n",
            args.port,
            args.port,
        )

    # Buka Perangkat Kamera
    logger.info("Membuka kamera device index %d (/dev/video%d)...", args.camera_id, args.camera_id)
    cap = cv2.VideoCapture(args.camera_id)
    if not cap.isOpened():
        logger.error(
            "GAGAL: Tidak dapat membuka kamera pada index %d.\n"
            "Periksa apakah kamera terpasang dengan: `ls -l /dev/video*`\n",
            args.camera_id,
        )
        return 1

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, args.width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, args.height)

    save_path = Path(args.save_dir) if args.save_dir else None
    if save_path:
        save_path.mkdir(parents=True, exist_ok=True)
        logger.info("Citra yang memiliki deteksi akan disimpan ke: %s", save_path)

    gui_available = args.gui
    window_name = "Smart Inspector - Live Palm Detection (RPi 5)"

    print("\n" + "=" * 70)
    print(" SMART INSPECTOR - LIVE CAMERA INFERENCE")
    print(f" Target Model : {cfg.name}")
    print(f" Kelas Target : {', '.join(cfg.labels)}")
    print(f" GUI Desktop  : {'Aktif (cv2.imshow)' if args.gui else 'Nonaktif (Gunakan --gui untuk buka jendela)'}")
    print(f" Web Stream   : {'Aktif di port ' + str(args.port) if args.web else 'Nonaktif (Gunakan --web untuk buka di browser)'}")
    print(" Tekan Ctrl + C di terminal untuk berhenti.")
    print("=" * 70 + "\n")

    frame_idx = 0
    total_inf_time = 0.0

    try:
        while True:
            t0 = time.perf_counter()
            ret, frame_bgr = cap.read()
            if not ret or frame_bgr is None:
                logger.warning("Gagal membaca frame dari kamera. Mencoba ulang...")
                time.sleep(0.1)
                continue

            frame_idx += 1
            frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)

            pre = preprocessor.preprocess(frame_rgb, cfg.input_spec)

            t_inf_start = time.perf_counter()
            preds = engine.predict(pre)
            inf_ms = (time.perf_counter() - t_inf_start) * 1000.0

            total_ms = (time.perf_counter() - t0) * 1000.0
            fps = 1000.0 / total_ms if total_ms > 0 else 0.0
            total_inf_time += inf_ms

            # Gambar visual bounding box jika GUI, Web, atau Save aktif
            if args.gui or args.web or save_path:
                frame_annotated = draw_bounding_boxes(frame_bgr.copy(), preds, fps, inf_ms)
            else:
                frame_annotated = frame_bgr

            # Update buffer Web Streamer jika aktif
            if args.web:
                ok, encoded_jpeg = cv2.imencode(".jpg", frame_annotated, [cv2.IMWRITE_JPEG_QUALITY, 75])
                if ok:
                    with latest_frame_lock:
                        latest_jpeg_bytes = encoded_jpeg.tobytes()

            # Tampilkan jendela GUI di Desktop / VNC jika diminta
            if gui_available:
                try:
                    cv2.imshow(window_name, frame_annotated)
                    # Tombol 'q' atau ESC untuk keluar
                    key = cv2.waitKey(1) & 0xFF
                    if key in (ord("q"), 27):
                        logger.info("Jendela GUI ditutup oleh pengguna.")
                        break
                except cv2.error as cv_err:
                    logger.warning(
                        "Gagal menampilkan jendela GUI cv2.imshow(): %s\n"
                        "Tips VNC / Headless: Pasang 'opencv-python' reguler atau gunakan mode Web Streamer: '--web'\n",
                        cv_err,
                    )
                    gui_available = False  # Matikan agar tidak spam error

            # Publikasi ROS 2 jika diaktifkan
            if publisher is not None:
                res_dict = normalizer.normalize_success(
                    model_id=cfg.model_id,
                    task_type=cfg.task_type,
                    output_type=cfg.output_type,
                    is_mock=False,
                    input_dimensions=pre.original_dimensions,
                    raw_predictions=preds,
                    inference_time_ms=inf_ms,
                    confidence_threshold=cfg.confidence_threshold,
                )
                publisher.publish_result(res_dict)

            # Log terminal live
            if preds:
                det_str = ", ".join([f"{p.label} ({p.confidence*100:.1f}%)" for p in preds])
                status_color = f"\033[92m{det_str}\033[0m"
            else:
                status_color = "\033[90mTidak ada objek\033[0m"

            print(
                f"[Frame #{frame_idx:05d}] "
                f"Total: {total_ms:5.1f} ms | "
                f"Inf CPU: {inf_ms:5.1f} ms | "
                f"FPS: {fps:4.1f} | "
                f"Deteksi ({len(preds)}): {status_color}"
            )

            if save_path and preds:
                img_out_file = save_path / f"det_{frame_idx:05d}.jpg"
                cv2.imwrite(str(img_out_file), frame_annotated)

    except KeyboardInterrupt:
        print("\n" + "-" * 70)
        logger.info("Deteksi dihentikan oleh pengguna.")
        if frame_idx > 0:
            avg_inf = total_inf_time / frame_idx
            logger.info(
                "Statistik: %d frame diproses | Rata-rata inferensi CPU: %.2f ms (~%.1f FPS)",
                frame_idx,
                avg_inf,
                1000 / avg_inf if avg_inf > 0 else 0,
            )
        print("-" * 70)
    finally:
        is_running = False
        cap.release()
        if gui_available:
            try:
                cv2.destroyAllWindows()
            except Exception:
                pass
        if publisher is not None:
            publisher.close()
        if web_server is not None:
            web_server.shutdown()

    return 0


if __name__ == "__main__":
    sys.exit(main())
