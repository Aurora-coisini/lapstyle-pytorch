# Architecture

LapStyle is a feed-forward, fixed-style style-transfer pipeline. One set of
weights corresponds to one style.

```mermaid
flowchart LR
    C[Content image] --> CP[Laplacian pyramid]
    S[Style image] --> SP[Laplacian pyramid]
    CP --> E1[VGG Encoder]
    SP --> E2[VGG Encoder]
    E1 --> D[DecoderNet + AdaIN]
    E2 --> D
    D --> R128[Draft 128]
    R128 --> U256[Upsample to 256]
    CP --> R256[RevisionNet 256]
    U256 --> R256
    R256 --> U512[Upsample to 512]
    CP --> R512[RevisionNet 512]
    U512 --> R512
    R512 --> O[Stylized output]
```

## Network Groups

| Group | Purpose |
|---|---|
| `net_enc` | VGG-based encoder used for content and style features |
| `net_dec` | Decoder with AdaIN fusion |
| `net_rev` | First revision network at 256 x 256 |
| `net_rev_2` | Second revision network at 512 x 512 |
| `netD` | PatchGAN discriminator used during training |

## AdaIN

AdaIN has no trainable parameters. It aligns the channel mean and variance of
content features to those of style features:

```text
AdaIN(c, s) = std(s) * (c - mean(c)) / std(c) + mean(s)
```

This is why no standalone `adain.pt` file exists. Decoder and revision weights
are stored inside the complete style-model packages.

## Laplacian Pyramid

The network constructs low-frequency drafts and high-frequency residuals at
multiple resolutions. The final result is produced by folding the residuals
back into the progressively upsampled draft.

The implementation follows the paper's three-stage order:

```text
128 draft -> 256 revision -> 512 revision
```
