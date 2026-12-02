# Dokumentasi Persiapan Dataset — Smart Inspector System

## 1. Sumber Dataset & Lisensi

| Aspek | Detail Terverifikasi |
| :--- | :--- |
| **Nama Proyek Sumber** | `oil-palm-plantation-dataset-swjqe-atw9m` (v1) |
| **Platform** | Roboflow Universe (`https://universe.roboflow.com/workspace-pyibe/oil-palm-plantation-dataset-swjqe-atw9m/dataset/1`) |
| **Sumber Data Asal** | *Oil Palm Plantation Dataset* oleh `MonKey` (`https://universe.roboflow.com/monkey/oil-palm-plantation-dataset`) |
| **Lisensi** | **CC BY 4.0** (Creative Commons Attribution 4.0 International) — mengizinkan penggunaan, adaptasi, dan distribusi dengan atribusi kepada pembuat asli. |
| **Format Anotasi** | YOLOv11 (`.txt` ternormalisasi + `data.yaml`) |
| **Pra-pemrosesan Bawaan** | *Auto-orientation* (EXIF stripping) & *Resize* ke `640 × 640` (Stretch), tanpa augmentasi tambahan. |

> **Catatan Dataset Sekunder (`PMC12152134`):** Dataset *Oil Palm Fruits Dataset* (`CC BY 4.0`, ~14.503 frame smartphone 320×640) **tidak digabungkan** ke baseline 4 kelas ini karena tidak memiliki anotasi `trunk` dan `frond`, sehingga pencampuran langsung akan menyebabkan *false negative* pada kedua kelas tersebut.

---

## 2. Hasil Audit Integritas & Distribusi Kelas Aktual

Hasil dari `python -m src.training.dataset_prep --dataset-dir models/train/datasets`:

- **Total Gambar Terdeteksi:** `604` gambar (`train`: 422, `valid`: 121, `test`: 61)
- **Total Bounding Box Valid:** `4.843` kotak pembatas
- **Label Hilang / Label Yatim:** `0` (`missing_label_files_count: 0`, `orphan_label_files_count: 0`)
- **Label Kosong (Gambar Latar):** `30` file (`train`: 22, `valid`: 8, `test`: 0)

### Distribusi Kelas Per Split
| Class ID | Nama Kelas | `train` | `valid` | `test` | Total | Persentase |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: |
| `0` | `ffb` | 844 | 185 | 103 | **1.132** | 23.4% |
| `1` | `flower` | 58 | 22 | 9 | **89** | **1.8%** |
| `2` | `frond` | 2.168 | 469 | 234 | **2.871** | 59.3% |
| `3` | `trunk` | 532 | 160 | 59 | **751** | 15.5% |

### Temuan Masalah Anotasi & Keterbatasan Dataset
1. **Anotasi Degenerate (Luas Nol):** Ditemukan **179** baris anotasi dengan `width = 0.0` atau `height = 0.0` (`train`: 130, `valid`: 27, `test`: 22) yang otomatis diabaikan oleh Ultralytics YOLO saat pelatihan.
2. **Ketidakseimbangan Kelas (*Class Imbalance*):** Kelas `flower` hanya memiliki **89 instans** (58 di *train*, 9 di *test*), jauh lebih sedikit dibandingkan `frond` (2.871 instans). Nilai AP/recall untuk `flower` perlu ditafsirkan secara hati-hati.
3. **Keterbatasan Domain:** Gambar pada dataset ini sebagian besar berupa foto dari permukaan tanah / jarak dekat (*ground-level* / gambar stok). **Akurasi pada citra udara drone belum dapat diklaim** sebelum model diuji langsung pada citra uji dari kamera drone.
