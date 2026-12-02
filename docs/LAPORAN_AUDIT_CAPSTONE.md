# Laporan Audit Teknis & Bahan Penyusunan Tugas Individu Capstone
**Proyek:** Low-Cost Multi-Task Smart Inspector System  
**Direktori Audit:** `d:\kuliah\Capstone\smart-inspector`  
**Branch Aktif:** `week-2` (commit `bfd747d`, dengan perubahan lokal belum di-*commit*)  
**Acuan Utama:** `Tugas Kuliah Capstone.pdf` *(persyaratan wajib)*; `Arik Dias Putra_064002300021.pdf` *(referensi struktur saja)*

---

## 1. Ringkasan Eksekutif Progres Individu

Berdasarkan audit *read-only* terhadap kode sumber, konfigurasi, artefak pelatihan model, dokumentasi, dan riwayat Git pada repositori `smart-inspector`, progres kontribusi individu (perancangan *companion computer*, persiapan Raspberry Pi 5, evaluasi model AI, serta fondasi integrasi ROS 2 dan API lokal) berada pada **tahap fondasi arsitektur selesai, pelatihan/ekspor *baseline* model AI awal sudah berjalan di laptop, dan pengujian inferensi langsung di Raspberry Pi 5 sedang berlangsung** (belum terintegrasi penuh dengan ROS 2 maupun server REST API lokal).

**Temuan Penting Audit (Perbedaan Konteks vs Kondisi Aktual Repositori):**
1. **Perubahan Belum Di-*Commit* di *Working Directory*:** Commit terakhir di Git (`bfd747d`, 18 November 2026) baru mencakup fondasi Minggu 1–2 (`MockInferenceEngine`). Namun di *working directory* saat ini sudah terdapat pengembangan lanjutan yang belum di-*commit*, meliputi skrip audit dataset & pelatihan YOLO11n (`src/training/train_yolo11n.py`), bobot terlatih `best.pt` dan `best.onnx` (`models/palm_parts/`), *engine* ONNX nyata (`src/inference/yolo_onnx_engine.py`), serta skrip kamera *live* dengan MJPEG web stream (`src/live_camera_detector.py`).
2. **Model Terlatih Saat Ini (1 Model 4-Kelas vs Target 5 Model):** Di `config/models.yaml`, kelima kategori model target (`health_inspector`, `pest_detector`, `disease_detector`, `flower_pollination`, `ripeness_ffb`) masih berstatus `is_placeholder: true` dan `framework: "mock"`. Sementara itu, model nyata yang sudah dilatih dan diekspor ke ONNX adalah **1 model *object detection* YOLO11n untuk 4 kelas bagian kelapa sawit (`ffb`, `flower`, `frond`, `trunk`)** yang dijalankan melalui `src/live_camera_detector.py`.
3. **Log Pengujian Inferensi RPi 5 & Laptop Belum Diarsipkan di Repo:** Angka pengukuran awal yang Anda sampaikan (Raspberry Pi 5: total ~159,8 ms, CPU inference ~137,4 ms, ~6,3 FPS; Laptop: total ~61,8 ms, CPU inference ~35,3 ms, ~16,2 FPS) **belum tersimpan** dalam berkas log atau laporan di repositori. Di `docs/WEEK2_REPORT.md`, metrik yang tercatat baru merupakan *benchmark* *Mock Mode* pada laptop (`22,479 ms` total siklus).
4. **Perbedaan OS Target Raspberry Pi 5:** Anda menginformasikan bahwa Raspberry Pi 5 sudah terpasang **Raspberry Pi OS**, sedangkan dokumentasi repositori (`docs/ENVIRONMENT_SETUP.md`) merekomendasikan **Ubuntu 24.04 LTS** untuk instalasi native `apt` ROS 2 Jazzy (karena pada Raspberry Pi OS berbasis Debian Bookworm, ROS 2 memerlukan Docker *container* atau kompilasi dari sumber).
5. **Status Unit Test:** Eksekusi `unittest` tidak dapat dijalankan dari lingkungan *sandbox* audit karena keterbatasan akses ke biner Python WindowsApps di luar *workspace*; oleh karena itu, status kelulusan *unit test* dicatat berdasarkan dokumentasi `docs/WEEK2_REPORT.md` (15/15 lulus pada fondasi Minggu 2) dan inspeksi kode `tests/test_training_and_onnx.py`.

---

## 2. Tabel Pemetaan Tanggung Jawab Individu vs Tanggung Jawab Tim

| Area / Komponen Sistem | Tanggung Jawab Individu (Anda) | Tanggung Jawab Tim Lain / Bersama | Bukti di Repositori |
| :--- | :--- | :--- | :--- |
| **Perancangan & Pengembangan *Companion Computer*** | Merancang arsitektur modular *pipeline* inferensi (`config`, `execution`, `inference`, `preprocessing`, `normalizer`) & *live camera runner*. | Tim integrasi wahana/drone (pemasangan fisik & suplai daya). | `src/main.py`, `src/inference/inference_manager.py`, `src/live_camera_detector.py` |
| **Persiapan Perangkat Raspberry Pi 5** | Menyiapkan OS, lingkungan Python/ONNX Runtime ARM64, pengujian inferensi lokal, dan rencana optimasi (NCNN, resolusi, *quantization*). | Pengadaan perangkat keras tim (jika dilakukan bersama). | `docs/ENVIRONMENT_SETUP.md`, `docs/RPI5_ONNX_GUIDE.md` |
| **Pelatihan, Pengujian & Evaluasi Model AI** | Mengaudit dataset publik Roboflow, melatih *baseline* YOLO11n (`best.pt`), mengekspor ke ONNX (`best.onnx`), dan menguji inferensi di laptop & RPi 5. | Penyediaan/pelatihan 5 model AI spesifik (`health`, `pest`, `disease`, `flower`, `ripeness`) oleh *AI trainer* tim (sesuai catatan di `models.yaml`). | `src/training/train_yolo11n.py`, `docs/DATASET_PREPARATION.md`, `models/palm_parts/training_metadata.json` |
| **Integrasi ROS 2 (`rclpy`)** | Membangun *wrapper* Publisher/Subscriber terisolasi (`rclpy` + *mock fallback*) dan menyambungkannya ke *pipeline* inferensi. | Node ROS 2 eksternal lain (mis. pengendali drone/sensor) jika ada. | `src/ros2/publisher.py`, `src/ros2/subscriber.py` |
| **Kontrak & Backend API Lokal** | Menyusun draf kontrak REST API (`docs/API_CONTRACT.md`) dan skema JSON terstandarisasi (`v1.0`) serta mengimplementasikan server API lokal nantinya. | **Tim Dashboard** (konsumsi API untuk visualisasi UI/Frontend). | `docs/API_CONTRACT.md`, `src/backend/api_contract_placeholder.md` |
| **Antarmuka Dashboard (UI/Frontend)** | **Bukan tanggung jawab individu** (eksplisit *out of scope*). | Sepenuhnya tanggung jawab **Tim Dashboard**. | `docs/PROJECT_OVERVIEW.md` |

---

## 3. Tabel Status Implementasi Sistem

| Komponen / Fitur | Status | Rincian Kondisi Aktual & Bukti |
| :--- | :---: | :--- |
| **Struktur Proyek, Konfigurasi YAML & Validasi** | **SELESAI** | `config/settings.yaml`, `config/models.yaml`, `src/execution/execution_config.py` terimplementasi dan teruji pada commit `edb3704`. |
| **Arsitektur Pipeline Inferensi Modular & Skema JSON v1.0** | **SELESAI** | `StandardImagePreprocessor`, `ModelLoader`, `ResultNormalizer` (`jsonschema`), dan `InferenceManager` (mode `sequential` & `parallel` dengan `ThreadPoolExecutor`) terimplementasi pada commit `bfd747d`. |
| **Draf Kontrak API Lokal (`v1`)** | **SELESAI** | Spesifikasi 5 endpoint (`GET /health`, `/status`, `/models`, `/results/latest`, `/results`) terdokumentasi di `docs/API_CONTRACT.md`. |
| **Audit Dataset Publik & Training Baseline YOLO11n + Ekspor ONNX** | **SELESAI** *(Belum di-commit)* | Audit 604 gambar di `models/palm_parts/dataset_audit.json`, pelatihan 50 epoch di GPU RTX 3050 Ti (`best.pt` 5,255 MB & `best.onnx` 10,172 MB) di `models/palm_parts/training_metadata.json`. |
| **Engine Inferensi ONNX Nyata & Live Camera Detector** | **SEDANG DIKERJAKAN** *(Belum di-commit)* | `YoloOnnxInferenceEngine` dan `src/live_camera_detector.py` sudah dibuat; pengujian awal di laptop & RPi 5 sudah dilakukan (menunggu arsip log), namun belum diintegrasikan ke `config/models.yaml` & `src/main.py`. |
| **Integrasi Eksekusi 5 Kategori Model AI Asli** | **BELUM DIMULAI** | Kelima model di `config/models.yaml` masih `is_placeholder: true` dan `framework: "mock"`; direktori `models/health/`, `pest/`, `disease/`, `flower/`, `ripeness/` baru berisi `README.md`. |
| **Instalasi & Pengujian ROS 2 Native di Raspberry Pi 5** | **BELUM DIMULAI** | Kode `src/ros2/publisher.py` & `subscriber.py` baru berjalan dalam mode *Mock fallback*; ROS 2 belum terinstal di RPi 5. |
| **Implementasi Server HTTP REST API Lokal (`src/backend/`)** | **BELUM DIMULAI** | Baru berupa dokumen kontrak (`docs/API_CONTRACT.md`) dan placeholder (`src/backend/api_contract_placeholder.md`). |
| **Optimasi Performa RPi 5 (NCNN, Resolusi, Model Ringan, Quantization)** | **RENCANA** | Baru berupa daftar rencana optimasi pasca-pengukuran baseline 6,3 FPS di RPi 5. |
| **Pengujian Ketahanan (*Red-Teaming / Robustness*) & Keamanan Perangkat** | **RENCANA** | Belum ada skenario *edge-case* lapangan atau uji keamanan API/perangkat yang dijalankan dan didokumentasikan. |

---

## 4. Bahan Laporan Lima Komponen Wajib (A–E)

### A. AI & DIGITAL ETHICS IMPACT ASSESSMENT

#### 1. Gambaran Sistem & Batas Tanggung Jawab Individu
**Low-Cost Multi-Task Smart Inspector System** adalah sistem *computer vision* berbasis perangkat *edge* (Raspberry Pi 5) untuk membantu inspeksi perkebunan kelapa sawit secara *offline* (tanpa ketergantungan internet). Secara arsitektural, sistem dirancang untuk menjalankan lima tugas AI (kesehatan tanaman, indikasi hama, indikasi penyakit, deteksi bunga/polinasi, dan kematangan TBS) secara *sequential* maupun *parallel*, lalu meneruskan hasil JSON terstandarisasi melalui ROS 2 dan API lokal ke dashboard.

**Batas Tanggung Jawab Individu:** Saya bertanggung jawab pada perancangan *companion computer*, penyiapan Raspberry Pi 5, evaluasi model AI *baseline*, serta integrasi ROS 2 dan API lokal. Pengembangan antarmuka *dashboard* bukan tanggung jawab saya. Pada tahap aktual saat ini, model yang sudah diuji secara nyata adalah **1 model *baseline* YOLO11n (4 kelas: `ffb`, `flower`, `frond`, `trunk`)**, sedangkan 5 model spesifik tugas masih berstatus *placeholder*.

#### 2. Analisis Risiko, Dampak, dan Rencana Mitigasi

| Kategori Risiko | Penjelasan Teknis pada Proyek | Dampak Terhadap Pengguna / Proses Inspeksi | Mitigasi yang **Sudah Diterapkan** | Mitigasi yang **Baru Direncanakan** |
| :--- | :--- | :--- | :--- | :--- |
| **Bias & Ketidakseimbangan Dataset** | Dataset publik `oil-palm-plantation-dataset-swjqe-atw9m` (604 gambar) memiliki ketimpangan kelas ekstrem: `frond` 2.871 kotak (59,3%) vs `flower` hanya 89 kotak (1,8%; 9 di *test split*). Gambar didominasi foto *ground-level*/stok, bukan citra kamera drone/kebun target (`docs/DATASET_PREPARATION.md`). | Model berisiko sering gagal mendeteksi objek minoritas (`flower`) dan performanya berpotensi turun drastis saat dihadapkan pada sudut pandang/pencahayaan kebun nyata (*domain shift*). | Melakukan audit dataset otomatis (`dataset_prep.py`), mencatat distribusi kelas per *split*, dan mendokumentasikan keterbatasan domain secara eksplisit di `docs/DATASET_PREPARATION.md`. | Mengumpulkan data uji lapangan aktual (sudut kamera operasional/drone), melakukan *re-training*/augmentasi kelas minoritas, dan melaporkan metrik per kelas, bukan hanya rata-rata. |
| **Salah Deteksi (*False Positive* & *False Negative*)** | Pada *validation set*, recall keseluruhan *baseline* masih rendah (`0,3641`), dan ditemukan 179 anotasi *degenerate* (`width=0` atau `height=0`) pada dataset asal (`models/palm_parts/dataset_audit.json`). | ***False Negative***: TBS siap panen, bunga reseptif, atau gejala hama/penyakit terlewat sehingga menurunkan hasil panen/penanganan dini.<br>***False Positive***: Daun/bayangan/objek lain terdeteksi sebagai TBS atau penyakit, memicu kesalahan estimasi panen atau penyemprotan yang tidak perlu. | Menerapkan penyaringan ambang *confidence* (`confidence_threshold`, default `0,30` di `live_camera_detector.py` dan `0,45–0,50` di `models.yaml`) serta NMS (`iou_threshold: 0,45`). | Kalibrasi ambang *confidence* berdasarkan kurva F1/PR per kelas, menyaring/membersihkan anotasi cacat, dan menguji pada kondisi pencahayaan/oklusi kebun nyata. |
| **Privasi & Keamanan Citra Perkebunan** | Kamera di lapangan dapat tanpa sengaja merekam pekerja kebun, kendaraan, atau infrastruktur operasional sensitif milik perusahaan perkebunan. Selain itu, skrip `live_camera_detector.py --web` membuka stream MJPEG pada `0.0.0.0:8080` tanpa autentikasi, dan `API_CONTRACT.md` merencanakan `Access-Control-Allow-Origin: *`. | Kebocoran data visual pekerja (data pribadi menurut UU No. 27 Tahun 2022 tentang Pelindungan Data Pribadi) atau akses tidak sah ke *stream* kamera dan data produktivitas kebun melalui jaringan Wi-Fi lokal. | Seluruh inferensi dijalankan secara lokal/*offline* di Raspberry Pi 5 tanpa mengirim citra ke *cloud*; penyimpanan gambar hasil deteksi (`--save-dir`) bersifat opsional dan mati secara *default*. | Menerapkan autentikasi (`X-API-Key` atau kontrol akses jaringan lokal/WPA2-3), membatasi port yang terbuka, menonaktifkan CORS *wildcard* pada produksi, dan tidak menyimpan *frame* yang memuat individu secara permanen. |
| **Transparansi & Salah Interpretasi Hasil** | Output inferensi hanya berupa *bounding box*, label kelas, dan skor *confidence*, yang bisa disalahartikan oleh pengguna lapangan sebagai keputusan mutlak agronomi. | Operator kebun/mandor panen dapat mengambil keputusan panen atau pengendalian hama yang keliru jika menganggap *confidence* model sebagai kepastian mutlak tanpa verifikasi manusia. | Skema JSON `v1.0` menyertakan field eksplisit `is_mock`, `status`, `confidence`, dan `error` (`result_normalizer.py`) agar sistem tidak menyembunyikan status placeholder/kegagalan. | Menetapkan prinsip *human-in-the-loop* (hasil sistem sebagai alat bantu indikasi, bukan keputusan otomatis final) dan menampilkan batasan/status model pada dokumentasi pengguna & API. |
| **Kegagalan Sistem / *Latency* Tinggi di *Edge*** | Pada Raspberry Pi 5, inferensi awal hanya mencapai ~6,3 FPS (total ~159,8 ms). Jika dijalankan untuk 5 model sekaligus tanpa optimasi, antrean *frame* dapat menumpuk atau perangkat mengalami *thermal throttling*. | Data inspeksi terlambat/hilang (*dropped frames*) saat wahana bergerak, menyebabkan area kebun tidak terinspeksi secara merata. | Menyediakan mode eksekusi `sequential` (hemat RAM/CPU) dan `timeout_ms` di `settings.yaml`, serta pencatatan telemetri CPU/RAM (`psutil`) di `InferenceManager`. | Menguji NCNN, penurunan resolusi input, model lebih ringan, dan *quantization*, serta melakukan uji ketahanan durasi panjang (*thermal stress test*) di RPi 5. |

---

### B. MODEL CARD / SYSTEM INTEGRITY DOCUMENTATION

> **Catatan Kejujuran Teknis:** Model Card ini mendokumentasikan model nyata yang **benar-benar telah dilatih dan diuji** di repositori (`models/palm_parts/best.onnx`). Kelima model spesifik di `config/models.yaml` (`health_inspector`, `pest_detector`, `disease_detector`, `flower_pollination`, `ripeness_ffb`) masih berstatus *placeholder/mock* sehingga belum memiliki Model Card evaluasi nyata.

#### 1. Spesifikasi Model & Data (`palm_parts_detector`)
| Atribut | Detail Terverifikasi di Repositori | Sumber Bukti |
| :--- | :--- | :--- |
| **Nama & Tugas Model** | `Oil Palm 4-Class Detector (YOLO11n ONNX)` — *Object Detection* 4 bagian kelapa sawit (`ffb`, `flower`, `frond`, `trunk`). | `src/live_camera_detector.py` |
| **Arsitektur & Bobot Dasar** | Ultralytics **YOLO11n** (*base weights*: `yolo11n.pt`, dilatih 50 *epoch*, `batch=8`, `amp=True`, `patience=15`). | `models/palm_parts/training_metadata.json` |
| **Format & Ukuran Bobot** | `best.pt` (**5,255 MB** / 5.509.779 byte) dan `best.onnx` opset 12 (**10,172 MB** / 10.666.331 byte). | `models/palm_parts/training_metadata.json` |
| **Resolusi Input & Pra-pemrosesan** | `640 × 640 × 3` (RGB, skala `0..1`, tensor NCHW `float32`). | `src/live_camera_detector.py` |
| **Konfigurasi Inferensi** | ONNX Runtime (`CPUExecutionProvider`, `intra_op_num_threads=4`), NMS NumPy (`conf=0,30`, `iou=0,45`). | `src/inference/yolo_onnx_engine.py` |
| **Sumber Dataset & Lisensi** | `oil-palm-plantation-dataset-swjqe-atw9m` (v1, Roboflow Universe), turunan *Oil Palm Plantation Dataset* oleh `MonKey`. Lisensi: **CC BY 4.0**. | `docs/DATASET_PREPARATION.md` |
| **Komposisi Dataset** | Total **604 gambar** (`train`: 422, `valid`: 121, `test`: 61) dan **4.843 *bounding box*** (`ffb`: 1.132, `flower`: 89, `frond`: 2.871, `trunk`: 751), plus 179 anotasi *degenerate* (diabaikan YOLO). | `models/palm_parts/dataset_audit.json` |
| **Lingkungan Pelatihan** | Laptop Windows dengan GPU **NVIDIA GeForce RTX 3050 Ti Laptop GPU** (VRAM 4.095,5 MB). | `models/palm_parts/training_metadata.json` |

#### 2. Hasil Evaluasi Akurasi (Dari `training_metadata.json`)
Evaluasi dilakukan menggunakan Ultralytics pada *validation split* (121 gambar) dan *test split* (61 gambar) sebelum ekspor/deployment penuh:

| Metrik Evaluasi | *Validation Split* (121 gambar) | *Test Split* (61 gambar) | Catatan Audit |
| :--- | :---: | :---: | :--- |
| **Precision (B)** | `0,8359` | `0,9736` | *Test split* hanya berisi 61 gambar (hanya 9 instans `flower`). |
| **Recall (B)** | `0,3641` | `0,7671` | *Recall* validasi rendah menunjukkan banyak objek belum terdeteksi. |
| **mAP50 (B)** | `0,3884` | `0,8602` | Kesenjangan besar antara val (`0,3884`) dan test (`0,8602`) perlu diinvestigasi. |
| **mAP50-95 (B)** | `0,2092` | `0,4675` | Pada `training_metadata.json`, ringkasan `per_class` hanya mencatat sebagian kelas (`val`: `ffb` ap50=0,0, `flower` ap50=0,7769; `test`: `ffb` ap50=0,8602). |

> **Peringatan Integritas:** Hasil inferensi visual pada beberapa frame kamera atau nilai *confidence* sesaat **tidak** mewakili akurasi model secara menyeluruh. Metrik di atas juga berasal dari dataset publik *ground-level*, bukan dari uji lapangan perkebunan/kamera drone.

#### 3. Perbandingan Performa Inferensi (Raspberry Pi 5 vs Laptop)
Data berikut merupakan hasil pengujian awal inferensi *object detection* yang Anda laporkan *(catatan: file log terminal asli belum diarsipkan di repositori)*:

| Metrik Performa | Raspberry Pi 5 (Raspberry Pi OS) | Laptop (Pengembangan) | Selisih / Interpretasi Awal |
| :--- | :---: | :---: | :--- |
| **Total Processing Time** | ~`159,8 ms` | ~`61,8 ms` | Laptop ~2,59× lebih cepat pada total waktu pemrosesan. |
| **CPU Inference Time** | ~`137,4 ms` | ~`35,3 ms` | Laptop ~3,89× lebih cepat pada eksekusi CPU inferensi. |
| **Throughput (FPS)** | ~`6,3 FPS` | ~`16,2 FPS` | RPi 5 belum mencapai target *real-time* tinggi (~15–30 FPS); diperlukan optimasi (NCNN, resolusi lebih kecil, model lebih ringan, *quantization*, optimasi *pipeline*). |

*(Sebagai pembanding, pada repositori `docs/WEEK2_REPORT.md`, tercatat pengukuran **Mock Mode** di Laptop Dell G15 AMD64: `per_model_inference_ms: 8,26 ms` dan `total_inference_time_ms: 22,479 ms`, yang tidak mewakili performa model neural network nyata).*

#### 4. Keterbatasan (*Limitations*), Skenario Tidak Disarankan, & Status Deployment
- **Keterbatasan:** (1) Kelas `flower` sangat sedikit (89 kotak total), sehingga deteksi bunga belum andal; (2) Dataset mayoritas foto *ground-level*/stok sehingga akurasi pada citra udara drone belum teruji; (3) Baru mendeteksi 4 bagian umum (`ffb`, `flower`, `frond`, `trunk`), **belum** membedakan tingkat kematangan TBS, penyakit, atau hama; (4) Performa di RPi 5 baru ~6,3 FPS dengan ONNX CPU.
- **Skenario Tidak Disarankan:** Tidak disarankan digunakan sebagai satu-satunya penentu keputusan panen/aplikasi pestisida otomatis tanpa verifikasi manusia, tidak disarankan untuk inspeksi udara drone tanpa *fine-tuning* & pengujian citra udara, dan tidak disarankan untuk pemantauan di malam hari/kondisi pencahayaan ekstrem tanpa evaluasi ulang.
- **Status Deployment di Raspberry Pi 5:** Pengujian awal inferensi *object detection* pada Raspberry Pi 5 (Raspberry Pi OS) sudah dilakukan, namun **belum** terintegrasi penuh dengan ROS 2, REST API lokal, maupun skema 5 model di `config/models.yaml`.

---

### C. RED-TEAMING & ROBUSTNESS TESTING REPORT

**Pemisahan Pengujian Fungsional vs *Red-Teaming / Robustness*:**
- **Pengujian Fungsional Biasa (Sudah Ada):** Unit test pada `tests/test_config.py`, `tests/test_ros2_poc.py`, `tests/test_inference.py`, dan `tests/test_training_and_onnx.py` memverifikasi pemuatan konfigurasi, konversi COCO→YOLO, NMS NumPy, validasi *array* citra dasar (`StandardImagePreprocessor.validate_image`), penanganan *error* file bobot hilang (`ModelLoadError`), dan alur Mock ROS 2.
- **Pengujian *Red-Teaming* & *Robustness* (Belum Dijalankan):** Pengujian ketahanan terhadap kondisi ekstrem kebun sawit, *edge-case* kamera/input rusak, stabilitas termal jangka panjang di Raspberry Pi 5, serta celah keamanan API/stream lokal **belum dijalankan dan belum memiliki bukti log**. Karena sistem ini berbasis *computer vision* (tidak menggunakan LLM), uji *prompt injection* **tidak relevan dan tidak dilakukan**.

Berikut matriks skenario pengujian ketahanan (*robustness*) dan keamanan yang dirancang khusus untuk proyek Smart Inspector:

| ID & Skenario Uji | Tujuan | Metode Pengujian | Status | Hasil Aktual | Bukti | Tindak Lanjut |
| :--- | :--- | :--- | :---: | :--- | :--- | :--- |
| **RT-01: Pencahayaan Rendah & *Backlight*** | Mengukur penurunan *recall*/*confidence* saat citra gelap (bawah kanopi) atau silau matahari (*backlight*). | Uji inferensi `best.onnx` pada set citra uji kebun saat pagi/sore/kanopi rapat dan *backlight*; bandingkan *false negative*. | **Belum Diuji** | Belum tersedia | Belum ada | Kumpulkan 20–50 sampel kondisi cahaya ekstrem & catat *recall*. |
| **RT-02: Citra *Blur* / Gerakan Kamera** | Menguji ketahanan deteksi saat kamera/drone bergerak (*motion blur*). | Berikan input video/gambar dengan *motion blur* (atau simulasi kernel *blur* terkontrol) ke `YoloOnnxInferenceEngine`. | **Belum Diuji** | Belum tersedia | Belum ada | Evaluasi ambang *blur* & pertimbangkan *shutter speed* kamera. |
| **RT-03: Oklusi Sebagian oleh Pelepah** | Menguji apakah TBS/bunga yang tertutup sebagian pelepah sawit masih terdeteksi. | Uji pada foto lapangan di mana objek `ffb`/`flower` tertutup 30–70% oleh `frond`. | **Belum Diuji** | Belum tersedia | Belum ada | Tambah data latih dengan augmentasi oklusi (*random erasing*/lapangan). |
| **RT-04: Objek Kecil / Jarak Jauh** | Mengukur batas jarak deteksi minimum pada resolusi `640×640` (relevan untuk rencana penurunan resolusi). | Uji gambar dengan ukuran *bounding box* objek `< 32×32` piksel dan bandingkan resolusi `640` vs `416`/`320`. | **Belum Diuji** | Belum tersedia | Belum ada | Tentukan jarak/ketinggian maksimum operasional kamera. |
| **RT-05: Banyak Objek dalam Satu *Frame*** | Menguji akurasi NMS dan *latency* saat satu frame berisi puluhan pelepah & banyak TBS sekaligus. | Uji frame padat objek; ukur waktu `_nms_numpy` dan *memory usage*. | **Belum Diuji** | Belum tersedia | Belum ada | Pastikan *post-processing* NMS tidak menjadi *bottleneck* CPU RPi 5. |
| **RT-06: *Background* Kompleks & Objek Mirip Target (*False Positive*)** | Menguji apakah tanah, rumput, tandan kosong, batu, atau bayangan salah terdeteksi sebagai `ffb`/`flower`. | Jalankan model pada gambar *non-target* (*negative samples* latar kebun tanpa buah/bunga). | **Belum Diuji** | Belum tersedia | Belum ada | Kalibrasi `confidence_threshold` dan tambah *background images* saat *retrain*. |
| **RT-07: *Frame* Kosong, Rusak, atau Format Tidak Valid** | Memastikan *pipeline* tidak *crash* saat kamera terputus, frame korup, atau input berdimensi salah. | Uji `StandardImagePreprocessor.validate_image` pada unit test (sudah ada untuk array kosong/salah channel) + cabut kamera USB saat `live_camera_detector.py` berjalan. | **Sebagian Diuji** *(Unit test array saja)* | Unit test array kosong/channel salah tertangani (`InputValidationError`); cabut kamera fisik di `live_camera_detector.py` belum diuji lognya. | `tests/test_inference.py`, `src/live_camera_detector.py` (baris 378–382) | Lakukan uji cabut kamera fisik pada RPi 5 dan simpan log terminalnya. |
| **RT-08: Input Gambar Resolusi & Rasio Aspek Berbeda** | Menguji konsistensi koordinat *bounding box* pada gambar non-persegi (mis. `640×480`, `1920×1080`). | Jalankan inferensi pada gambar berbagai rasio aspek dan verifikasi pemetaan koordinat ke dimensi asli. | **Belum Diuji** | Belum tersedia *(perlu cek efek resize stretch vs letterbox)*. | Belum ada | Verifikasi akurasi posisi kotak pada `live_camera_detector.py` (`640×480` → `640×640`). |
| **RT-09: Uji Ketahanan Durasi Panjang (*Thermal & Stability*) di RPi 5** | Memantau suhu CPU, *thermal throttling*, kestabilan FPS, dan kebocoran RAM saat berjalan lama. | Jalankan `live_camera_detector.py` atau *loop* inferensi terus-menerus selama 30–60 menit di RPi 5 sambil mencatat `vcgencmd measure_temp`, FPS, dan RSS RAM. | **Belum Diuji** | Belum tersedia | Belum ada | Jalankan *soak test* 30–60 menit di RPi 5 dan rekam grafik suhu vs FPS. |
| **RT-10: Keamanan *Stream* Web, API Lokal & Perangkat RPi 5** | Mencegah akses ilegal ke *stream* kamera, endpoint API, dan sistem OS Raspberry Pi 5 di jaringan lokal. | Audit port terbuka (`ss`/`nmap`), uji akses `--web` (port 8080) & API tanpa kredensial, cek kata sandi default SSH RPi. | **Belum Diuji** | Saat ini `--web` di `live_camera_detector.py` bind ke `0.0.0.0:8080` tanpa autentikasi; API belum dibangun. | `src/live_camera_detector.py` (baris 332), `docs/API_CONTRACT.md` | Terapkan autentikasi API (`X-API-Key`), tutup port tidak perlu, dan ubah kredensial default RPi 5. |

---

### D. ACADEMIC & ENGINEERING INTEGRITY LOG

| Nama AI & Pengembang | Tujuan Penggunaan | Tahapan Pekerjaan yang Dibantu | Bentuk Kontribusi AI | Cara Saya Memverifikasi Hasil | Perubahan / Koreksi yang Saya Lakukan | Bukti Pendukung |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **ChatGPT (OpenAI)** | Perencana, pendamping analisis teknis, dan pembantu perancangan solusi/arsitektur. | Perancangan arsitektur sistem *companion computer*, struktur modular repositori, pemetaan 5 tugas AI, dan penyusunan rencana optimasi RPi 5. | Memberikan saran struktur direktori, opsi arsitektur *sequential* vs *parallel*, serta daftar pertimbangan teknis optimasi inferensi *edge*. | Membandingkan rancangan dengan kebutuhan proposal Capstone, spesifikasi Raspberry Pi 5, dan kontrak dengan Tim Dashboard. | Menyesuaikan struktur proyek, parameter `config/settings.yaml`, serta memisahkan komponen ROS 2 agar tetap dapat diuji di Windows tanpa ROS 2. | `docs/PROJECT_OVERVIEW.md`, `config/settings.yaml` |
| **Gemini (Google)** | Pembantu *coding* dan eksplorasi solusi implementasi. | Pembuatan *boilerplate* kode Python (`execution_config.py`, *pipeline* inferensi, *training script*, `yolo_onnx_engine.py`, `live_camera_detector.py`), skrip *unit test*, dan eksplorasi *debugging*. | Menghasilkan draf fungsi/modul Python, skrip konversi/audit dataset, serta implementasi *wrapper* ONNX Runtime & MJPEG streamer. | Menjalankan kode secara langsung di laptop (`.venv`) dan Raspberry Pi 5, memeriksa log error, membandingkan metrik waktu proses & FPS, serta menjalankan *unit test*. | Memperbaiki bug jalur file/konfigurasi, menambahkan *task type* `palm_parts_detection` di `execution_config.py` dan `result_normalizer.py`, menyesuaikan threshold dan parameter eksekusi agar sesuai perangkat keras aktual. | `src/main.py`, `tests/test_training_and_onnx.py`, `git diff` lokal |

#### Draf Pernyataan Orisinalitas
> Saya menyatakan bahwa seluruh perancangan sistem *companion computer*, penyiapan perangkat Raspberry Pi 5, pengujian model AI, serta keputusan arsitektur dan implementasi pada proyek **Low-Cost Multi-Task Smart Inspector System** berada di bawah tanggung jawab saya sebagai pengembang individu pada bagian tersebut. Perangkat AI generatif (**ChatGPT** dari OpenAI dan **Gemini** dari Google) hanya digunakan sebagai alat bantu perencanaan, analisis, dan penulisan kode sebagaimana tercatat pada log di atas. Seluruh keluaran AI telah saya jalankan, uji, periksa, perbaiki, dan sesuaikan sendiri agar memenuhi kebutuhan dan batasan proyek Capstone tim kami.

---

### E. CRITICAL REFLECTION & CASE SYNTHESIS BRIEF

> **Status Kelengkapan Sumber Kuliah Umum:** Anda belum melampirkan catatan, transkrip, atau materi pembicara kuliah umum *"Intelligence Meets Integrity: Shaping the Future of Trustworthy AI and Digital Innovation"*. Oleh karena itu, bagian gagasan narasumber di bawah ini ditandai dengan `[PERLU DILENGKAPI USER]` agar Anda mengisinya sesuai paparan aktual pembicara. Untuk studi kasus nyata, dipilih makalah **Beery, S., Van Horn, G., & Perona, P. (2018), *"Recognition in Terra Incognita"* (ECCV 2018)** karena sangat relevan dengan *object detection* di lingkungan alam/perkebunan dan risiko *domain shift* yang sudah terdeteksi pada audit dataset proyek ini.

#### Draf Esai Refleksi Kritis (±620 Kata — Target 500–800 Kata)

**Menjembatani Akurasi Laboratorium dan Keandalan Lapangan pada Sistem Inspeksi Sawit**

Kuliah umum bertema *"Intelligence Meets Integrity: Shaping the Future of Trustworthy AI and Digital Innovation"* menegaskan bahwa keberhasilan sistem kecerdasan buatan tidak cukup diukur dari kecanggihan algoritma atau tingginya skor akurasi di lingkungan pengujian tertutup. `[PERLU DILENGKAPI USER: Tambahkan 2–3 kalimat mengenai gagasan utama dan nama pembicara kuliah umum yang Anda hadiri, misalnya poin pembicara tentang transparansi, keadilan, akuntabilitas, atau keandalan sistem AI di dunia nyata.]` Pesan tersebut menuntut pengembang untuk memandang integritas rekayasa—kejujuran terhadap keterbatasan data, pengujian kondisi nyata, dan kehati-hatian dalam pengambilan keputusan—sebagai bagian inti dari perancangan sistem, bukan sekadar pelengkap administratif.

Pelajaran penting mengenai kesenjangan antara performa laboratorium dan keandalan dunia nyata terlihat jelas dalam studi kasus ilmiah *"Recognition in Terra Incognita"* yang dipublikasikan oleh Sara Beery, Grant Van Horn, dan Pietro Perona pada *European Conference on Computer Vision* (ECCV) 2018. Dalam penelitian tersebut, para penulis mengevaluasi model *computer vision* (klasifikasi dan deteksi objek) pada dataset *Caltech Camera Traps* untuk memantau satwa di alam terbuka. Secara teknis, model-model mutakhir tersebut mampu mencapai performa sangat tinggi ketika diuji pada lokasi kamera yang sama dengan data latih (*cis-locations*). Namun, ketika model yang sama diuji pada lokasi baru yang belum pernah dilihat saat pelatihan (*trans-locations*), performa generalisasinya turun drastis. Analisis mereka membuktikan bahwa model cenderung mengalami *overfitting* terhadap konteks lingkungan—seperti latar belakang vegetasi, pencahayaan, dan sudut kamera—alih-alih benar-benar mempelajari fitur objek target secara tangguh.

Temuan kasus *Terra Incognita* memiliki relevansi langsung dengan proyek **Low-Cost Multi-Task Smart Inspector System** yang sedang saya kerjakan pada bagian *companion computer* Raspberry Pi 5. Saat ini, model *baseline* YOLO11n yang saya latih menggunakan dataset publik Roboflow (`604` gambar, 4 kelas: `ffb`, `flower`, `frond`, `trunk`) mencatat *precision* `0,9736` dan `mAP50` `0,8602` pada *test split*, namun *recall* pada *validation split* baru mencapai `0,3641` (`mAP50` `0,3884`). Lebih penting lagi, hasil audit dataset menunjukkan bahwa citra latih didominasi foto jarak dekat (*ground-level*) dengan ketimpangan kelas yang tajam (kelas `flower` hanya memiliki `89` *bounding box* dibanding `2.871` pada `frond`). Sebagaimana kasus *Terra Incognita*, angka evaluasi pada *test split* yang berasal dari distribusi yang sama berisiko memberikan rasa aman semu (*false confidence*). Ketika perangkat Raspberry Pi 5 nantinya dibawa langsung ke kebun kelapa sawit dengan latar belakang pelepah yang kompleks, pencahayaan terik atau redup di bawah kanopi, serta sudut pandang kamera yang berbeda, model berpotensi mengalami kegagalan generalisasi yang serupa.

Dari sintesis kuliah umum dan studi kasus tersebut, saya menarik empat pelajaran praktis bagi pengembangan lanjutan proyek ini. Pertama, saya tidak akan mengklaim kesiapan akurasi lapangan hanya berdasarkan metrik *test split* dataset publik maupun sekadar keberhasilan inferensi beberapa *frame* kamera (saat ini ~6,3 FPS di Raspberry Pi 5). Kedua, dalam proses optimasi ke depan—seperti evaluasi NCNN, penurunan resolusi input, atau *quantization*—setiap peningkatan kecepatan harus diuji berdampingan dengan metrik akurasi per kelas agar kelas minoritas seperti bunga sawit tidak semakin terabaikan. Ketiga, sistem perlu menjalani pengujian ketahanan (*robustness testing*) pada kondisi pencahayaan redup, *backlight*, oklusi pelepah, dan durasi operasi panjang di Raspberry Pi 5. Keempat, secara etis dan operasional, keluaran deteksi sistem harus diposisikan sebagai alat bantu indikasi bagi pekerja atau mandor kebun, bukan keputusan agronomi mutlak tanpa verifikasi manusia.

Dengan demikian, integritas dalam proyek Capstone ini berarti bersikap jujur terhadap apa yang sudah berjalan—yaitu fondasi *pipeline* dan *baseline* ONNX—serta transparan mengenai hal yang masih dalam proses seperti integrasi ROS 2, API lokal, dan validasi lapangan, demi menghasilkan teknologi pertanian yang benar-benar dapat dipercaya.

**Rujukan Kasus Terverifikasi:**
- Beery, S., Van Horn, G., & Perona, P. (2018). *Recognition in Terra Incognita*. Proceedings of the European Conference on Computer Vision (ECCV 2018), 456–473. *(Juga tersedia di CVF Open Access / arXiv:1807.04975).*

---

## 5. Daftar Bukti yang Ditemukan di Repositori

1. **Riwayat & Struktur Git:**
   - Commit `edb3704` (`feat(week-1)`): Fondasi konfigurasi, POC ROS 2, dan kontrak API.
   - Commit `bfd747d` (`feat(week-2)`): Pipeline inferensi modular, `MockInferenceEngine`, `ResultNormalizer`, dan laporan Minggu 2.
   - *Uncommitted working tree* pada branch `week-2`: Penambahan `src/training/`, `src/inference/yolo_onnx_engine.py`, `src/live_camera_detector.py`, `models/palm_parts/`, `docs/DATASET_PREPARATION.md`, `docs/RPI5_ONNX_GUIDE.md`.
2. **Konfigurasi & Kode Sumber:**
   - `config/settings.yaml`: Konfigurasi `runtime_mode: "mock"`, `execution.mode: "sequential"`, `ros2.enabled: false`, `api.enabled: false`.
   - `config/models.yaml`: Registri 5 model target (semua `is_placeholder: true`).
   - `src/execution/execution_config.py`: Validator konfigurasi (dengan tambahan lokal `palm_parts_detection`).
   - `src/inference/inference_manager.py`: Orkestrator `sequential`/`parallel` & telemetri `psutil` + deteksi RPi via `/proc/device-tree/model`.
   - `src/inference/yolo_onnx_engine.py`: *Engine* ONNX Runtime CPU + NMS NumPy.
   - `src/live_camera_detector.py`: Deteksi kamera langsung + stream MJPEG (`port 8080`) + opsi `--ros2`.
   - `src/ros2/publisher.py` & `src/ros2/subscriber.py`: *Wrapper* `rclpy` dengan *fallback* mock.
3. **Artefak Pelatihan, Dataset & Evaluasi:**
   - `models/palm_parts/dataset_audit.json` & `docs/DATASET_PREPARATION.md`: Audit 604 gambar, 4.843 kotak, lisensi CC BY 4.0, 179 anotasi *degenerate*.
   - `models/palm_parts/training_metadata.json`: Hasil pelatihan YOLO11n (`best.pt` 5,255 MB, `best.onnx` 10,172 MB), metrik val & test.
   - `models/palm_parts/runs/yolo11n_palm_baseline/results.csv` & grafik kurva (`BoxF1_curve.png`, `BoxPR_curve.png`, `confusion_matrix.png`, dll.).
4. **Pengujian Unit:**
   - `tests/test_config.py`, `tests/test_ros2_poc.py`, `tests/test_inference.py`, `tests/test_training_and_onnx.py`.

---

## 6. Daftar Informasi yang Belum Tersedia & Perlu Dilengkapi

1. **Materi/Catatan Kuliah Umum:** Nama pembicara, tanggal pelaksanaan (jika berbeda dari dokumen contoh), dan poin-poin gagasan utama pembicara untuk melengkapi Bagian E.
2. **Log & Screenshot Pengujian Aktual RPi 5 vs Laptop:** Bukti terminal atau log CSV yang memuat angka `159,8 ms / 137,4 ms / 6,3 FPS` (RPi 5) dan `61,8 ms / 35,3 ms / 16,2 FPS` (Laptop), beserta informasi jenis kamera, resolusi tangkapan, dan kondisi objek saat diuji.
3. **Kepastian OS Raspberry Pi 5 & Rencana ROS 2:** Konfirmasi apakah Raspberry Pi OS yang terpasang adalah 64-bit (`aarch64`) dan apakah tim akan menggunakan Docker untuk ROS 2 di Raspberry Pi OS atau beralih ke Ubuntu 24.04 LTS sesuai rekomendasi `docs/ENVIRONMENT_SETUP.md`.
4. **Status 5 Model Spesifik Tim:** Siapa anggota tim yang bertanggung jawab melatih 5 model spesifik (`health`, `pest`, `disease`, `flower`, `ripeness`) atau apakah strategi tim berubah menjadi menggabungkan beberapa kelas ke dalam satu model *multi-class*.
5. **Hasil Eksekusi `unittest` Terbaru:** Mengingat `test_training_and_onnx.py` belum ter-commit dan *sandbox* tidak dapat memanggil biner Python WindowsApps, perlu konfirmasi hasil eksekusi lokal `.\.venv\Scripts\python.exe -m unittest discover -s tests -p "test_*.py" -v`.

---

## 7. Rekomendasi Lampiran (Screenshot, Log, Tabel, & Grafik)

1. **Screenshot Terminal Pengujian RPi 5 & Laptop:** Tangkapan layar output `live_camera_detector.py` (memperlihatkan `Total ms`, `Inf CPU ms`, `FPS`, dan deteksi) pada Raspberry Pi 5 dan Laptop sebagai bukti tabel perbandingan performa.
2. **Screenshot Visual Deteksi (`--web` atau `--save-dir`):** 2–3 contoh hasil deteksi *bounding box* pada objek sawit nyata (dan 1 contoh *false positive*/*false negative* jika ada, untuk kejujuran Bagian B & C).
3. **Grafik Evaluasi Pelatihan dari `models/palm_parts/runs/yolo11n_palm_baseline/`:** Lampirkan `results.png`, `confusion_matrix_normalized.png`, dan `BoxPR_curve.png` pada bagian Model Card.
4. **Grafik Perbandingan Performa RPi 5 vs Laptop:** Grafik batang sederhana membandingkan *Total Time (ms)*, *CPU Inference Time (ms)*, dan *FPS* kedua perangkat.
5. **Log Hasil `unittest`:** Salinan output terminal saat menjalankan seluruh *unit test* (4 file tes di `tests/`).

---

## 8. Kesimpulan Progres Individu & Prioritas Pekerjaan Berikutnya

Secara keseluruhan, fondasi arsitektur perangkat lunak *companion computer* sudah kuat, modular, dan terdokumentasi dengan baik, serta sudah memiliki *baseline* model YOLO11n ONNX yang berjalan di laptop dan Raspberry Pi 5 (~6,3 FPS). Namun, sistem masih berada pada fase transisi dari prototipe awal menuju integrasi penuh.

**Prioritas Pekerjaan Berikutnya:**
1. **Merapikan & Mengarsipkan Repositori:** Simpan log benchmark RPi 5/Laptop ke folder `docs/` atau `outputs/` dan lakukan *commit* terstruktur atas pekerjaan pelatihan YOLO11n dan `live_camera_detector.py` (setelah Anda verifikasi).
2. **Optimasi Inferensi Raspberry Pi 5:** Uji ekspor **NCNN** dan penurunan resolusi input (`416×416` atau `320×320`) atau *INT8 quantization* untuk menaikkan FPS dari ~6,3 FPS menuju target operasional.
3. **Uji Ketahanan (*Red-Teaming / Robustness*):** Jalankan skenario **RT-01 s.d. RT-10** (terutama *soak test* suhu & FPS di RPi 5 serta uji citra lapangan nyata).
4. **Finalisasi OS & Instalasi ROS 2 di RPi 5:** Pastikan jalur instalasi ROS 2 (Ubuntu 24.04 native atau Docker di Raspberry Pi OS) lalu uji `publisher.py` & `subscriber.py` secara native.
5. **Implementasi Server HTTP REST API (`src/backend/`):** Bangun server sesuai `docs/API_CONTRACT.md` lengkap dengan autentikasi `X-API-Key` untuk konsumsi Tim Dashboard.

---

### Checklist Konfirmasi Mandiri Sebelum Laporan Final Dibuat
- [ ] Saya telah melengkapi nama pembicara, tanggal, dan gagasan utama kuliah umum pada Bagian E sesuai catatan/materi resmi kuliah tamu.
- [ ] Saya telah melampirkan screenshot/log terminal aktual dari pengujian Raspberry Pi 5 (~159,8 ms / 6,3 FPS) dan Laptop (~61,8 ms / 16,2 FPS).
- [ ] Saya telah mengonfirmasi spesifikasi Raspberry Pi OS (64-bit) dan strategi instalasi ROS 2 yang dipilih tim.
- [ ] Saya telah menjalankan ulang seluruh *unit test* (`unittest discover`) secara lokal dan memastikan seluruhnya lulus.
- [ ] Saya telah memeriksa bahwa tidak ada klaim bahwa ROS 2, API lokal, maupun 5 model spesifik sudah selesai diimplementasikan.
- [ ] Saya telah memverifikasi bahwa hanya **ChatGPT** dan **Gemini** yang tercantum pada *Academic & Engineering Integrity Log*.
