# Perbandingan model pada split validasi

Kriteria pemilihan: sensitivitas lesi pada 1.0 FPPI (validasi). Test set tidak dipakai.

| Model | imgsz | TTA | AP@0.5 val | Sens@0.5FPPI | Sens@1FPPI | Sens@2FPPI | Ambang operasi | Sens / FPPI pada ambang |
|---|---|---|---|---|---|---|---|---|
| train-23 | 640 | tidak | 0.452 | 0.582 | 0.633 | 0.633 | 0.025 | 0.633 / 0.985 |
| train-23+tta **(terpilih)** | 640 | ya | 0.454 | 0.643 | 0.653 | 0.663 | 0.067 | 0.653 / 0.662 |
| ft_no_blur_640 | 640 | tidak | 0.308 | 0.510 | 0.531 | 0.602 | 0.096 | 0.531 / 0.601 |
| ft_no_blur_640+tta | 640 | ya | 0.333 | 0.510 | 0.602 | 0.653 | 0.098 | 0.602 / 0.943 |
