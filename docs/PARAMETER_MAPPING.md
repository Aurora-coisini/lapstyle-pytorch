# Parameter Mapping

The converter keeps learned numerical values unchanged while remapping names
and framework-specific buffers.

## Network Groups

| Group | Paddle tensors | PyTorch tensors |
|---|---:|---:|
| `net_enc` | 28 | 28 |
| `net_dec` | 20 | 20 |
| `net_rev` | 12 | 12 |
| `net_rev_2` | 12 | 12 |
| `netD` | 14 | 14 |
| **Total** | **86** | **86** |

## BatchNorm Rules

| Paddle key suffix | PyTorch key suffix |
|---|---|
| `._mean` | `.running_mean` |
| `._variance` | `.running_var` |
| not present | `.num_batches_tracked` |

`num_batches_tracked` is a PyTorch-only buffer. The converter initializes it
with a zero scalar.

## VGG Encoder Mapping

Paddle stores the encoder as a flat sequential index. PyTorch groups it into
five encoder blocks:

| Paddle index range | PyTorch prefix |
|---|---|
| 0-3 | `enc_1` |
| 4-10 | `enc_2` |
| 11-17 | `enc_3` |
| 18-30 | `enc_4` |
| 31-43 | `enc_5` |

Paddle VGG contains six trailing tensors that are not part of the LapStyle
encoder. They are explicitly recorded and ignored rather than silently lost.

## Exactness Check

Both converted model packages passed:

```text
checked_tensor_count = 86
exact_tensor_equality = true
passed = true
```
