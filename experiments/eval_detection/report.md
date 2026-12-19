# Detection Evaluation Report

- Weights: `runs/detect/train-23/weights/best.pt`
- Images: `data/yolo/images/test` | Labels: `data/yolo/labels/test`
- IoU threshold: 0.5 | Image-level score threshold: 0.25
- Bootstrap resamples: 300 (95% percentile CI over images)

| Group | N imgs | N GT | AP@0.5 [95% CI] | Sens@1FPPI [95% CI] | Img-level Sens [95% CI] | Img-level Spec |
|---|---|---|---|---|---|---|
| overall | 613 | 162 | 0.275 [0.210, 0.350] | 0.512 [0.448, 0.599] | 0.450 [0.372, 0.537] | 0.988 |
| region:hand | 246 | 95 | 0.300 [0.223, 0.395] | 0.516 [0.415, 0.609] | 0.474 [0.367, 0.586] | 0.982 |
| region:hip | 19 | 2 | 0.125 [0.071, 0.250] | 0.500 [0.500, 0.500] | 0.000 [0.000, 0.000] | 1.000 |
| region:leg | 335 | 64 | 0.259 [0.168, 0.383] | 0.531 [0.400, 0.658] | 0.425 [0.290, 0.580] | 0.993 |
| region:shoulder | 13 | 1 | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 0.917 |

## Sensitivity at FPPI operating points (overall)

| FPPI | 0.125 | 0.25 | 0.5 | 1.0 | 2.0 | 4.0 | 8.0 |
|---|---|---|---|---|---|---|---|
| Sens | 0.340 | 0.389 | 0.444 | 0.512 | 0.593 | 0.623 | 0.623 |

![FROC](froc.png)

_Notes: lesion-level sensitivity uses greedy IoU matching at the stated threshold. Groups with very few images (e.g. hip/shoulder) have wide CIs — interpret with caution. These metrics are the technical gate before the reader study in docs/protocol_reader_study.md._