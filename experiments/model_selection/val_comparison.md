# Perbandingan model pada split validasi

Kriteria pemilihan: sensitivitas lesi pada 1.0 FPPI (validasi). Test set tidak dipakai.

| Model | imgsz | TTA | AP@0.5 val | Sens@0.5FPPI | Sens@1FPPI | Sens@2FPPI | Ambang operasi | Sens / FPPI pada ambang |
|---|---|---|---|---|---|---|---|---|
| train-23 | 640 | tidak | 0.452 | 0.582 | 0.633 | 0.633 | 0.025 | 0.633 / 0.985 |
| train-23+tta **(terpilih)** | 640 | ya | 0.454 | 0.643 | 0.653 | 0.663 | 0.067 | 0.653 / 0.662 |
| ft_baseline_1024 | 1024 | tidak | 0.366 | 0.490 | 0.541 | 0.622 | 0.053 | 0.541 / 0.982 |
| ft_baseline_1024+tta | 1024 | ya | 0.361 | 0.520 | 0.592 | 0.653 | 0.085 | 0.592 / 0.889 |
