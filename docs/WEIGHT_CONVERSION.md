# Paddle-to-PyTorch Weight Conversion

The converter is intentionally split into two processes so PaddlePaddle and
PyTorch do not need to be installed in the same environment.

```text
Paddle checkpoint
    -> export_paddle.py -> neutral .npz + metadata
    -> convert_to_torch.py -> PyTorch .pt package
    -> check_mapping.py -> exact tensor comparison
```

## Why Two Steps?

- Paddle uses different parameter names.
- BatchNorm state names differ between frameworks.
- Some framework metadata has no tensor equivalent.
- Keeping a neutral `.npz` makes conversion auditable.

## Verified Results

For both `starrynew` and `stars`:

```text
checked tensors: 86
exact equality: true
passed: true
```

## Commands

Set the upstream reference project and Python executables:

```bash
export PADDLE_ROOT=/path/to/LapStyle
export PADDLE_PYTHON=/path/to/paddle/python
export PYTHON=/path/to/torch/python
bash scripts/convert_weights.sh
```

See `weight_convert/README.md` for individual converter commands.
See [`PARAMETER_MAPPING.md`](PARAMETER_MAPPING.md) for the complete naming and
BatchNorm mapping rules.
