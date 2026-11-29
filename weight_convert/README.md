# Weight Conversion

Conversion is split into two stages so Paddle and PyTorch environments remain
independent:

1. `export_paddle.py` runs in the Paddle environment and exports a neutral
   `.npz` file.
2. `convert_to_torch.py` runs in the PyTorch environment, maps names and tensor
   layouts, validates shapes, and writes a PyTorch `.pt` checkpoint.

Scripts:

```text
export_paddle.py
convert_to_torch.py
check_mapping.py
```

The conversion does not change learned numerical values. It changes container
format, parameter names, BatchNorm buffer names, and any layout that differs
between the two frameworks.

Run the complete conversion and validation pipeline:

```bash
bash scripts/convert_weights.sh
```

For more detail, see `../docs/WEIGHT_CONVERSION.md` and
`../docs/PARAMETER_MAPPING.md`.
