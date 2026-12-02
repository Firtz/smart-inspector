# Panduan Pengujian ONNX di Raspberry Pi 5 (8GB RAM)

Dokumen ini menjelaskan cara menguji model deteksi multi-objek `best.onnx` (4 kelas: `ffb`, `flower`, `frond`, `trunk`) secara **offline** pada **Raspberry Pi 5 (64-bit Linux + ROS 2)**.

---

## 1. Persiapan File di Raspberry Pi 5

1. Salin file model hasil ekspor dari laptop pengembangan ke Raspberry Pi 5 (karena bobot `.onnx` diabaikan oleh Git):
   ```bash
   scp models/palm_parts/best.onnx pi@<IP_RPI5>:~/smart-inspector/models/palm_parts/best.onnx
   ```
2. Pastikan `onnxruntime` (ARM64 `aarch64` CPU) sudah terinstal di `.venv` Raspberry Pi 5:
   ```bash
   source ~/smart-inspector/.venv/bin/activate
   pip install onnxruntime numpy PyYAML psutil jsonschema
   ```

---

## 2. Pengujian Inferensi Offline di Raspberry Pi 5

Jalankan skrip inferensi lokal menggunakan `YoloOnnxInferenceEngine` (memakai `CPUExecutionProvider`, tanpa koneksi internet):

```bash
python3 -m src.main --image tests/assets/sample_palm.ppm
```

Atau jalankan benchmark berulang pada gambar uji untuk mengukur latensi inferensi CPU ARM Cortex-A76 dan penggunaan RAM:

```bash
python3 -c "
import time
from pathlib import Path
from src.execution.execution_config import load_app_config
from src.inference.inference_manager import InferenceManager
from src.inference.preprocessor import load_image_from_path

cfg = load_app_config()
mgr = InferenceManager(cfg)
mgr.load_active_models()
img = load_image_from_path(Path('tests/assets/sample_palm.ppm'))

# Warmup
mgr.run_inspection_cycle(img)

times = []
for _ in range(10):
    res, metrics = mgr.run_inspection_cycle(img)
    times.append(metrics.total_inference_time_ms)

print('is_raspberry_pi:', metrics.is_raspberry_pi)
print('avg_ms:', round(sum(times)/len(times), 2), 'min_ms:', round(min(times), 2), 'max_ms:', round(max(times), 2))
print('memory_rss_mb:', metrics.memory_rss_mb)
"
```

---

## 3. Integrasi ROS 2 di Raspberry Pi 5

Setelah `source /opt/ros/jazzy/setup.bash` (Ubuntu 24.04) atau `humble` (Ubuntu 22.04):
1. Set `ros2.enabled: true` di `config/settings.yaml` (atau `export SMART_INSPECTOR_ROS2_ENABLED=true`).
2. Jalankan publisher pipeline dan subscriber verifier pada dua terminal:
   - Terminal 1: `python3 -m src.main`
   - Terminal 2: `python3 -m src.ros2.subscriber`
3. Topik `/smart_inspector/inference/results` akan membawa payload JSON standar (`schema_version: "1.0"`, `is_mock: false`) berisi daftar deteksi `ffb`, `flower`, `frond`, dan `trunk` beserta `bounding_box` dan `confidence`.
