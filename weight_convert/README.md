# Weight Conversion

Install GPU PaddlePaddle, then run:

```bash
PADDLE_ROOT=/path/to/LapStyle \
PYTHON=/path/to/python \
bash scripts/convert_weights.sh
```

The pipeline is:

```text
export_paddle.py -> convert_to_torch.py -> check_mapping.py
```

See [`../docs/WEIGHT_CONVERSION.md`](../docs/WEIGHT_CONVERSION.md) for details.
