# Installation

## Recommended CUDA Environment

Tested environment:

```text
Python 3.12
PyTorch 2.8.0+cu128
RTX 4090
CUDA 12.8 PyTorch wheels
```

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements-cu128.txt
```

## Portable Installation

Install the correct PyTorch wheel for the target accelerator first, then install
the remaining dependencies:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

For CPU inference, pass `--device cpu` to `infer/infer.py`.

## Verification

```bash
python - <<'PY'
import torch
import torchvision
import cv2
import yaml
print("torch", torch.__version__, "cuda", torch.cuda.is_available())
print("torchvision", torchvision.__version__)
print("opencv", cv2.__version__)
print("yaml", yaml.__version__)
PY
```
