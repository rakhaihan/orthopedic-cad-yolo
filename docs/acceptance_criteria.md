# Kriteria Penerimaan (Acceptance Criteria)

**Ditetapkan:** 16 Desember 2026, saat run training `ft_no_blur_640` sedang berjalan dan **sebelum** model baru mana pun dievaluasi di test set.
**Diketahui saat menetapkan:** hasil baseline `train-23` pada test set (Sens@1FPPI 0,512 [0,448–0,599]; AP@0.5 0,275) dan hasil classifier ResNet50 (AUC 0,906). Kriteria detektor sengaja ditetapkan **di atas** baseline, sehingga baseline tidak lolos.

Setiap kriteria diturunkan dari hazard H1–H7 dan diperiksa terhadap file evidence yang tercantum di kolom terakhir.

## Lingkup penggunaan yang dinilai
Alat bantu *second-reader* untuk riset/pendidikan, bukan perangkat diagnostik. Region **in-scope** adalah region yang punya ≥ 30 lesi beranotasi di test set; region lain dinyatakan **out-of-scope** dan diberi peringatan di UI.

## Kriteria

| ID | Hazard | Kriteria | Sumber evidence |
|---|---|---|---|
| AC-1 | H1 | Sensitivitas lesi pada **1 FPPI ≥ 0,60** (seluruh test set), dengan batas bawah CI 95% **≥ 0,50** | `experiments/eval_detection_final/metrics.json` |
| AC-2 | H1 | Untuk setiap region in-scope (hand, leg): Sens@1FPPI **≥ 0,55** | idem, per region |
| AC-3 | H1, H5 | Region dengan < 30 lesi di test set (hip, shoulder) **tidak diklaim** performanya: dinyatakan out-of-scope dan UI menampilkan peringatan | model card + UI |
| AC-4 | H2 | Pada ambang operasi yang dipilih dari FROC **validasi**: FPPI test **≤ 1,0** dan spesifisitas level-gambar **≥ 0,90** | idem |
| AC-5 | H3 | Classifier sumber Grad-CAM: **AUC ≥ 0,85** dengan batas bawah CI 95% **≥ 0,80**; UI melabeli heatmap sebagai "kontributor skor, bukan lokasi diagnosis" | `experiments/eval_classifier/metrics.json`, screenshot UI |
| AC-6 | H4 | Loader menolak bobot pickled dan bobot dengan layout asing; hash SHA-256 bobot aktif tampil di UI | `tests/test_model_provenance.py`, screenshot UI |
| AC-7 | H6 | Tidak ada gambar yang sama di dua split; class map dataset konsisten dengan anotasi COCO (0 mismatch); 0 bbox invalid | `tests/test_splits.py`, `experiments/annotation_audit.json` |
| AC-8 | H6 | Tidak ada kebocoran **tingkat pasien** antar split | *Tidak dapat diverifikasi*: FracAtlas tidak menyediakan ID pasien, dan 396 gambar bertanda `multiscan`. Klaim terkait wajib `needsSupport`. |
| AC-9 | H7 | Citra upload tidak disimpan ke disk: inferensi berjalan di memori tanpa file sementara, tidak ada log berisi citra | `tests/test_inference_service.py::test_inference_never_writes_upload_to_disk` |
| AC-10 | semua | Seluruh unit test lulus | output `pytest`, CI |

## Aturan penilaian
- Pemilihan model dan ambang operasi **hanya** memakai split validasi. Test set dievaluasi **satu kali** untuk model final.
- Kriteria yang tidak terpenuhi **tidak diubah** setelah hasil keluar. Claim terkait diberi `needsSupport` (bukti kurang) atau `defeated` dengan counter-evidence (`isCounter = true`) bila data membantahnya.
