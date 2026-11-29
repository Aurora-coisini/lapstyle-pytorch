# Model Weights

Model binaries are published as GitHub Release assets and are not stored in
Git history.

## Download

Open the `v0.1.0` release page and download:

```text
lapstyle-pytorch-weights-v0.1.0.tar.gz
SHA256SUMS.release.txt
```

The README's relative release link is:

```text
../../releases/tag/v0.1.0
```

## Install

```bash
tar -xzf lapstyle-pytorch-weights-v0.1.0.tar.gz
cp -R lapstyle-pytorch-weights-v0.1.0/weights/. weights/
```

The archive already uses the expected directory layout:

```text
weights/
├── converted/
│   ├── vgg_normalised.pt
│   ├── starrynew.pt
│   └── stars.pt
└── trained/
    └── circuit/
        ├── draft128/iter_30000_weight.pt
        ├── revision256/iter_30000_weight.pt
        └── revision512/iter_30000_weight.pt
```

## Verify

From the repository root:

```bash
shasum -a 256 -c weights/SHA256SUMS
```

The committed `weights/SHA256SUMS` contains the expected hash for every file.
