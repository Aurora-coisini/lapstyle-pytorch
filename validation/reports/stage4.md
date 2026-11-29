# Stage 4 Report

Status: complete. All three `circuit` stages reached 30,000 iterations using
native PyTorch training.

## Training result

```text
CIRCUIT_TRAINING_COMPLETE
elapsed_seconds=8081
elapsed_time=2h 14m 41s
```

Stage timing:

| Stage | Iterations | Time |
|---|---:|---:|
| Draft128 | 30,000 | 1,766.2 s / 29m 26s |
| Revision256 | 30,000 | 3,085.9 s / 51m 26s |
| Revision512 | 30,000 | 3,218.3 s / 53m 38s |

Final reported losses:

| Stage | Total loss | Content | Style | rEMD | Content relative | GAN G |
|---|---:|---:|---:|---:|---:|---:|
| Draft128 | 12.3845 | 3.4987 | 0.4594 | 0.4136 | 0.1987 | n/a |
| Revision256 | 21.0263 | 7.4131 | 0.7275 | 0.3167 | 0.4022 | 1.8285 |
| Revision512 | 15.5211 | 8.1947 | 0.3622 | 0.1365 | 0.2375 | 1.0745 |

The loss values are raw training logs. Multi-term LossStyle objectives are not
directly comparable across stages because each stage has a different objective.

## Final weights

```text
draft128/iter_30000_weight.pt
draft128/iter_30000_checkpoint.pt
revision256/iter_30000_weight.pt
revision256/iter_30000_checkpoint.pt
revision512/iter_30000_weight.pt
revision512/iter_30000_checkpoint.pt
```

Final weight SHA-256:

```text
Draft128:
3c70c162ca82e709968719dd6be95c9341b9c46469ffe6acdcf83aad06d2fe91

Revision256:
31e50a500761e5ee47ef5d78d5c347848619fbbf350cf832963677033beb5c46

Revision512:
cc6adcf6b3fdcb4916adff81c42b5a894cd538dc508f837d330ba74c5fa029b7
```

## Inference outputs

Final Revision512 weights generated four `circuit` result groups. Each contains
only:

```text
content.png
style.png
stylized.png
```

All four stylized outputs passed automated validation:

- Output dimensions match the corresponding content image.
- Images contain three RGB channels.
- Images are nonblank and retain substantial pixel variance and entropy.

Stylized SHA-256:

```text
139: 299109ccbe1d1a8219d9a52c562bd41a0dcddae5588827cd68524a5a79b556ef
285: 0b7940066b7b244788b5f79a927aaca381cf49547d821b5f5d0ba6a6a2f2c173
632: f51d71857d69328815f58378a97de6b6f08209cb1bed2227f1a3186d06651ce4
724: dbd5367ec25d9aefb6ed151e3b127358f62c985c2873b7f656a3a9de5871bb26
```

## Reproducible artifacts

```text
verification/stage4_circuit_training/metrics/training_summary.json
verification/stage4_circuit_training/metrics/*_metrics.csv
verification/stage4_circuit_training/metrics/*_curves.png
verification/stage4_circuit_training/output_validation.json
verification/stage4_circuit_training/circuit_contact_sheet.png
results/training/circuit/*.log
results/training/circuit/training_complete.txt
results/inference/circuit/<content-id>/
weights/trained/circuit/SHA256SUMS
```
