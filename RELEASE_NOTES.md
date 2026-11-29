# LapStyle-PyTorch v0.1.0

Initial public research-preview release.

## Highlights

- PyTorch reconstruction of the LapStyle Laplacian Pyramid Network.
- PaddlePaddle-to-PyTorch conversion tools and validation reports.
- Exact conversion for `starrynew` and `stars`: 86/86 tensors.
- Eight Paddle/PyTorch inference comparisons passed.
- Native PyTorch `circuit` training for 3 x 30,000 iterations.
- Portable training, inference, and conversion scripts.
- Public sample images, training curves, validation metrics, and logs.

## Model Weights

Download `lapstyle-pytorch-weights-v0.1.0.tar.gz` from this release and follow
`weights/README.md` to install it.

The archive contains:

- converted VGG, `starrynew`, and `stars` packages;
- PyTorch-trained `circuit` Draft128, Revision256, and Revision512 weights;
- an internal `SHA256SUMS` file.

## Important Scope Notes

- Model binaries, COCO images, checkpoints, and virtual environments are not
  committed to Git.
- This is a fixed-style-per-model implementation.
- The repository is a research reproduction and not a production photo editor.

## Validation

- Minimum Gaussian SSIM: `0.99994147`.
- Maximum MAE: `0.0221` uint8 levels.
- `circuit` training time: `8,081` seconds on one RTX 4090.
