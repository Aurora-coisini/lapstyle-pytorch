# Validation

This directory contains curated evidence from the reference environment.

## Key Results

| Check | Result |
|---|---|
| Network groups | 5/5 matched |
| Converted tensors | 86/86 exact |
| Cross-framework comparisons | 8/8 passed |
| Minimum SSIM | `0.99994147` |
| Maximum MAE | `0.0221` uint8 levels |
| Circuit training | 3 x 30,000 iterations |
| Circuit output validation | 4/4 passed |

## Files

```text
json/
├── inference_comparison.json
├── network_alignment.json
├── output_validation.json
├── starrynew_check.json
├── stars_check.json
└── training_summary.json
```

Some raw JSON files retain paths from the original server environment. They
are included as provenance, not as required local paths.

Full raw logs and internal stage reports are retained in the private local
archive and are intentionally excluded from the public repository.
