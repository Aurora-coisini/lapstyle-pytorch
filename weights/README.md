# Model Weights

Model binaries are published as GitHub Release assets and are not stored in
Git history.

## Download

Download the weight archive from the
[`v0.1.0` release](https://github.com/Aurora-coisini/lapstyle-pytorch/releases/tag/v0.1.0):

```text
lapstyle-pytorch-weights-v0.1.0.tar.gz
```

## Install

Extract it at the repository root:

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
