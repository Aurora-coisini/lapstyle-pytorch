# Contributing

Contributions are welcome, especially:

- additional validation data;
- training and inference performance improvements;
- tests and portability fixes;
- documentation corrections;
- architecture-level research extensions.

## Development Setup

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Before Opening a Pull Request

1. Keep network parameter names compatible unless the change is explicitly a
   new architecture.
2. Add validation evidence for numerical or behavioral changes.
3. Do not commit model binaries, COCO images, virtual environments, or local
   server paths.
4. Run:

```bash
python -m compileall network model train infer weight_convert
bash -n scripts/*.sh
```

5. Describe the exact commands and environment used to verify the change.

## Attribution

This repository is derived from PaddleGAN's Apache-2.0 LapStyle
implementation. Preserve upstream notices and clearly document new
contributions.
