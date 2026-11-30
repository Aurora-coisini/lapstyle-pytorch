# Examples

Small CC-licensed COCO validation images and style images used by the
documentation and inference examples.

```text
examples/
├── content/    COCO validation images
├── style/      Fixed-style reference images
└── output/
    ├── starrynew/   Converted-weight inference examples
    ├── stars/       Converted-weight inference examples
    └── circuit/     Native PyTorch training examples
```

The `starrynew` and `stars` images verify the converted weights. The `circuit`
images come from the model trained natively in this repository.

The published `circuit` model was trained on COCO `train2017`; these example
content images are from COCO `val2017`.
