# Detection Evaluation Report

- Weights: `runs/detect/train-23/weights/best.pt`
- Images: `data/yolo/images/test` | Labels: `data/yolo/labels/test`
- IoU threshold: 0.5 | Image-level score threshold: 0.06658021360635757
- Bootstrap resamples: 1000 (95% percentile CI over images)

| Group | N imgs | N GT | AP@0.5 [95% CI] | Sens@1FPPI [95% CI] | Img-level Sens [95% CI] | Img-level Spec |
|---|---|---|---|---|---|---|
| overall | 613 | 162 | 0.285 [0.225, 0.365] | 0.519 [0.442, 0.600] | 0.783 [0.710, 0.853] | 0.878 |
| region:hand | 246 | 95 | 0.333 [0.249, 0.437] | 0.537 [0.439, 0.644] | 0.782 [0.692, 0.868] | 0.798 |
| region:hip | 19 | 2 | 0.333 [0.200, 0.667] | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 0.889 |
| region:leg | 335 | 64 | 0.244 [0.160, 0.352] | 0.516 [0.390, 0.659] | 0.800 [0.667, 0.921] | 0.925 |
| region:shoulder | 13 | 1 | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 0.833 |

## Sensitivity at FPPI operating points (overall)

| FPPI | 0.125 | 0.25 | 0.5 | 1.0 | 2.0 | 4.0 | 8.0 |
|---|---|---|---|---|---|---|---|
| Sens | 0.327 | 0.401 | 0.469 | 0.519 | 0.617 | 0.660 | 0.673 |

![FROC](froc.png)

_Notes: lesion-level sensitivity uses greedy IoU matching at the stated threshold. Groups with very few images (e.g. hip/shoulder) have wide CIs — interpret with caution. These metrics are the technical gate before the reader study in docs/protocol_reader_study.md._