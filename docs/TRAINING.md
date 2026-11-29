# Training

## Data

The content dataset used in the reference experiment was COCO `train2017`
with 118,287 images. COCO is not redistributed by this repository.

Expected layout:

```text
data/
└── coco/
    └── train2017/
        ├── 000000000009.jpg
        └── ...
```

Download it from <https://cocodataset.org/#download>.

## Three Stages

```bash
bash scripts/train_circuit.sh
```

The script runs:

| Stage | Crop size | Iterations | Output |
|---|---:|---:|---|
| Draft128 | 128 | 30,000 | `weights/trained/circuit/draft128` |
| Revision256 | 256 | 30,000 | `weights/trained/circuit/revision256` |
| Revision512 | 512 | 30,000 | `weights/trained/circuit/revision512` |

The reference full run took 8,081 seconds on one RTX 4090.

## Direct Training Entry

```bash
python train/main.py \
  --config train/configs/circuit_draft.yaml \
  --stage draft \
  --output-dir weights/trained/circuit/draft128
```

The later stages load the preceding final weight:

```text
Revision256 loads Draft128
Revision512 loads Revision256
```

## Outputs

Each stage writes:

- `iter_XXXXX_weight.pt`
- `iter_XXXXX_checkpoint.pt`

Training logs are written by the helper script to
`results/training/circuit/`.
