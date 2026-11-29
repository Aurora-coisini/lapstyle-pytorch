# Changelog

All notable changes to this project are documented here.

## [0.1.0] - 2026-11-29

### Added

- PyTorch implementation of the LapStyle Encoder, DecoderNet, RevisionNet,
  AdaIN, Laplacian pyramid, and PatchGAN discriminator.
- Paddle-to-PyTorch weight export, mapping, conversion, and exact tensor
  validation tools.
- Three-stage PyTorch training pipeline for fixed-style models.
- Public sample content and style images.
- Validation reports, network-alignment metrics, Paddle/PyTorch comparison
  metrics, training curves, and selected training logs.
- Portable inference, training, and weight-conversion scripts.
- Apache-2.0 license, upstream attribution, model card, and release manifest.

### Validated

- `starrynew` and `stars`: 86/86 converted tensors exactly equal.
- Eight cross-framework inference comparisons passed.
- `circuit` training completed 3 x 30,000 iterations in 8,081 seconds.
