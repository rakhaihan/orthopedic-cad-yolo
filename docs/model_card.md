# Model card — Modul Inferensi Deteksi dan Penjelasan Fraktur (CAD-Ortopedi)

Angka kinerja **tidak** ditulis tangan di sini; sumbernya
`runs/deployment.json`, `experiments/eval_detection*/metrics.json`, dan
`experiments/eval_classifier/metrics.json`.

## Intended use

- **Tujuan**: alat bantu *second-reader* untuk riset dan pendidikan. Klinisi membaca radiograf secara
  mandiri lebih dulu, lalu membandingkan bacaannya dengan temuan model.
- **Bukan** perangkat diagnostik. UI tidak pernah menyatakan citra "normal". "Tidak ada temuan" berarti
  tidak ada kotak di atas ambang operasi, **bukan** bukti tidak ada fraktur.
- **Pengguna**: tenaga kesehatan terlatih (asumsi A1).
- **Region in-scope**: tangan dan tungkai. Panggul dan bahu **di luar cakupan validasi** (2 dan 1 lesi uji);
  UI menampilkan peringatan bila region tersebut dipilih.
- **Input**: satu radiograf proyeksi (JPG/PNG), sisi pendek ≥ 256 px, citra grayscale. Bukan CT/MRI/DICOM mentah.

## Komponen

| Komponen | Model | Peran |
|---|---|---|
| Detektor | YOLOv8m (Ultralytics 8.4), 1 kelas `fractured` | Kotak temuan + skor |
| Classifier | ResNet50 (timm), biner fraktur/non-fraktur, input 224 px | Sumber Grad-CAM++ dan P(fraktur) tingkat citra |
| Penjelasan | Grad-CAM++ (`pytorch-grad-cam` 1.5.5) | Layer opsional "kontributor skor, bukan lokasi fraktur" |

Model yang dipakai UI, hash SHA-256-nya, preprocessing, dan ambang operasinya dibaca dari
`runs/deployment.json` (ditulis oleh `scripts/write_deployment_record.py`). Tanpa file itu, UI memakai
baseline train-23 dan menandai ambangnya "tidak dikalibrasi".

## Data

- **FracAtlas** (Abedeen et al., 2023): 4.083 radiograf, 717 citra fraktur, anotasi bbox COCO.
- Split terstratifikasi (fraktur × region) train/val/test = 2.858 / 612 / 613 citra (`data/splits/`).
- Test set: 613 citra, 120 fraktur, 162 lesi (tangan 95, tungkai 64, panggul 2, bahu 1).
- Audit anotasi: `experiments/annotation_audit.json` (0 bbox invalid, class map konsisten).

## Pelatihan

| | train-23 (terpilih) | Run 1 `ft_no_blur_640` | Run 2 `ft_baseline_1024` |
|---|---|---|---|
| Inisialisasi | `yolov8m.pt` (COCO) | train-23, head dilatih ulang (nc 2→1) | train-23, semua bobot (nc 2) |
| Preprocessing | CLAHE + blur 5×5 | CLAHE tanpa blur | CLAHE + blur 5×5 |
| imgsz | 640 | 640 | 1024 (dibangun dari citra asli) |
| Augmentasi | rotasi ±15°, flip 0,5, mosaic 1,0 | sama | sama |
| Epoch / patience | 100 / 100 | 13 dari 40 / 12 (early stop) | 40 / 10 |
| Seed | 0 | 42 | 42 |

Pemilihan model dan ambang memakai **split validasi** (`scripts/select_operating_point.py`, ambang
dengan sensitivitas tertinggi pada FPPI ≤ 1). Test set dievaluasi sekali untuk model terpilih.

## Kinerja

Model terpilih (split validasi): **train-23 + TTA**, ambang operasi 0,0666 (sensitivitas maksimum pada
FPPI ≤ 1 di validasi). Evaluasi test sekali (613 citra, 162 lesi, CI 95% bootstrap):

| | Nilai |
|---|---|
| AP@0,5 | 0,285 [0,225–0,365] |
| Sens@1FPPI keseluruhan | 0,519 [0,442–0,600] |
| Sens@1FPPI tangan / tungkai | 0,537 [0,439–0,644] / 0,516 [0,390–0,659] |
| Pada ambang operasi: FPPI, sens / spes citra | 0,98; 0,783 / 0,878 |
| Classifier ResNet50 AUC | 0,906 [0,876–0,934] |

Kriteria AC-1, AC-2, dan AC-4 **tidak** terpenuhi. Kandidat lain yang dicoba (fine-tune tanpa blur 640 px,
fine-tune 1024 px, masing-masing dengan/tanpa TTA) lebih buruk di validasi
(`experiments/model_selection/val_comparison.md`).

## Keterbatasan yang diketahui

- TTA dengan ambang rendah menghasilkan kotak yang saling bertumpuk pada satu fraktur; kotak duplikat dihitung sebagai FP.
- Recall detektor terbatas; lesi kecil (median bbox ≈ 0,4 % area citra) paling sering terlewat (H1).
- Panggul dan bahu tidak dapat divalidasi (MC1).
- FracAtlas tidak memuat ID pasien; kebocoran tingkat pasien antar split tidak dapat dikesampingkan (MC2).
- Kesesuaian lokasi heatmap dengan fraktur belum diukur (G11); heatmap tidak boleh dibaca sebagai lokasi.
- Data berasal dari institusi terbatas; kinerja pada alat/rumah sakit lain belum diketahui.

## Privasi

Citra upload diproses di memori. Tidak ada file sementara, cache disk, atau log berisi citra (AC-9,
`tests/test_inference_service.py::test_inference_never_writes_upload_to_disk`).
