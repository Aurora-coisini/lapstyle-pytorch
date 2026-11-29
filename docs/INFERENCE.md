# Inference

## Required Files

The inference entry point loads:

1. a style-model weight package;
2. the converted normalised VGG package;
3. one content image;
4. one style image.

The style image should match the style used to train or convert the selected
weights.

## Single Image

```bash
python infer/infer.py \
  --content examples/content/000000000139.jpg \
  --style examples/style/circuit.jpg \
  --weights weights/trained/circuit/revision512/iter_30000_weight.pt \
  --vgg-weights weights/converted/vgg_normalised.pt \
  --output outputs/circuit/000000000139 \
  --device cuda
```

## All Example Images

```bash
bash scripts/infer_circuit.sh
```

Change `STYLE_WEIGHTS`, `STYLE_IMAGE`, and `OUTPUT_ROOT` to run another style.

## Supported Style Packages

```text
starrynew:
  weights/converted/starrynew.pt
  examples/style/starrynew.png

stars:
  weights/converted/stars.pt
  examples/style/stars.png

circuit:
  weights/trained/circuit/revision512/iter_30000_weight.pt
  examples/style/circuit.jpg
```

All styles require:

```text
weights/converted/vgg_normalised.pt
```
