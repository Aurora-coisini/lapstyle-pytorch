# Release Guide

## v0.1.0 Assets

Upload this archive and checksum file to the GitHub Release:

```text
lapstyle-pytorch-weights-v0.1.0.tar.gz
SHA256SUMS.release.txt
```

The archive contains `SHA256SUMS` and all six weights under the expected
`weights/` directory layout.

Expected archive SHA-256:

```text
e8cf098b68ae2fa45811d87f849bb84dc851954062ac2f396023e75474929c0a
```

## Release Title

```text
LapStyle-PyTorch v0.1.0: PyTorch port, converted weights, and circuit model
```

## Release Notes

```text
Initial research-preview release.

- PyTorch reconstruction aligned with PaddleGAN LapStyle.
- Converted starrynew and stars weights with 86/86 exact tensors.
- Eight Paddle/PyTorch inference comparisons passed.
- Native PyTorch circuit model trained for 3 x 30,000 iterations.

Model binaries are release assets and are intentionally excluded from Git.
```

## After Uploading

1. Verify every asset against `weights/SHA256SUMS`.
2. Download one asset from GitHub and compare its hash.
3. Confirm the README release link opens the release page.
4. Create the `v0.1.0` tag.
