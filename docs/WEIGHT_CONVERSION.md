# Paddle-to-PyTorch Weight Conversion

Install GPU PaddlePaddle:

```bash
python -m pip install paddlepaddle-gpu
```

Use a CUDA build compatible with the installed PyTorch version.

Set the Paddle source path and run the converter:

```bash
PADDLE_ROOT=/path/to/LapStyle \
PYTHON=/path/to/python \
bash scripts/convert_weights.sh
```

The converter maps parameter names and BatchNorm buffers, then checks every
converted tensor against the Paddle source.

See `weight_convert/README.md` for individual converter commands.
See [`PARAMETER_MAPPING.md`](PARAMETER_MAPPING.md) for the complete naming and
BatchNorm mapping rules.
