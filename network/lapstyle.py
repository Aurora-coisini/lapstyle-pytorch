"""PyTorch LapStyle networks aligned with PaddleGAN."""

from typing import Mapping, Optional

import torch  # noqa: F401 - keep the module-level torch attribute public
import torch.nn as nn
import torch.nn.functional as F


def calc_mean_std(feat, eps=1e-5):
    size = feat.shape
    assert len(size) == 4
    n, c = size[:2]
    flat = feat.reshape(n, c, -1)
    mean = flat.mean(dim=2).reshape(n, c, 1, 1)
    std = (flat.var(dim=2, unbiased=True) + eps).sqrt().reshape(
        n, c, 1, 1
    )
    return mean, std


def adaptive_instance_normalization(content_feat, style_feat):
    assert content_feat.shape[:2] == style_feat.shape[:2]
    style_mean, style_std = calc_mean_std(style_feat)
    content_mean, content_std = calc_mean_std(content_feat)
    normalized = (content_feat - content_mean) / content_std
    return normalized * style_std + style_mean


class ResnetBlock(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.conv_block = nn.Sequential(
            nn.ReflectionPad2d(1),
            nn.Conv2d(dim, dim, (3, 3)),
            nn.ReLU(),
            nn.ReflectionPad2d(1),
            nn.Conv2d(dim, dim, (3, 3)),
        )

    def forward(self, x):
        return x + self.conv_block(x)


class ConvBlock(nn.Module):
    def __init__(self, dim1, dim2):
        super().__init__()
        self.conv_block = nn.Sequential(
            nn.ReflectionPad2d(1),
            nn.Conv2d(dim1, dim2, (3, 3)),
            nn.ReLU(),
        )

    def forward(self, x):
        return self.conv_block(x)


class DecoderNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.resblock_41 = ResnetBlock(512)
        self.convblock_41 = ConvBlock(512, 256)
        self.resblock_31 = ResnetBlock(256)
        self.convblock_31 = ConvBlock(256, 128)
        self.convblock_21 = ConvBlock(128, 128)
        self.convblock_22 = ConvBlock(128, 64)
        self.convblock_11 = ConvBlock(64, 64)
        self.upsample = nn.Upsample(scale_factor=2, mode="nearest")
        self.final_conv = nn.Sequential(
            nn.ReflectionPad2d(1),
            nn.Conv2d(64, 3, (3, 3)),
        )

    def forward(self, content_features, style_features):
        out = adaptive_instance_normalization(
            content_features["r41"], style_features["r41"]
        )
        out = self.resblock_41(out)
        out = self.convblock_41(out)

        out = self.upsample(out)
        out = out + adaptive_instance_normalization(
            content_features["r31"], style_features["r31"]
        )
        out = self.resblock_31(out)
        out = self.convblock_31(out)

        out = self.upsample(out)
        out = out + adaptive_instance_normalization(
            content_features["r21"], style_features["r21"]
        )
        out = self.convblock_21(out)
        out = self.convblock_22(out)

        out = self.upsample(out)
        out = self.convblock_11(out)
        return self.final_conv(out)


class Encoder(nn.Module):
    def __init__(self, vgg_state_dict: Optional[Mapping] = None):
        super().__init__()
        vgg_net = nn.Sequential(
            nn.Conv2d(3, 3, (1, 1)),
            nn.ReflectionPad2d(1),
            nn.Conv2d(3, 64, (3, 3)),
            nn.ReLU(),
            nn.ReflectionPad2d(1),
            nn.Conv2d(64, 64, (3, 3)),
            nn.ReLU(),
            nn.MaxPool2d((2, 2), (2, 2), (0, 0), ceil_mode=True),
            nn.ReflectionPad2d(1),
            nn.Conv2d(64, 128, (3, 3)),
            nn.ReLU(),
            nn.ReflectionPad2d(1),
            nn.Conv2d(128, 128, (3, 3)),
            nn.ReLU(),
            nn.MaxPool2d((2, 2), (2, 2), (0, 0), ceil_mode=True),
            nn.ReflectionPad2d(1),
            nn.Conv2d(128, 256, (3, 3)),
            nn.ReLU(),
            nn.ReflectionPad2d(1),
            nn.Conv2d(256, 256, (3, 3)),
            nn.ReLU(),
            nn.ReflectionPad2d(1),
            nn.Conv2d(256, 256, (3, 3)),
            nn.ReLU(),
            nn.ReflectionPad2d(1),
            nn.Conv2d(256, 256, (3, 3)),
            nn.ReLU(),
            nn.MaxPool2d((2, 2), (2, 2), (0, 0), ceil_mode=True),
            nn.ReflectionPad2d(1),
            nn.Conv2d(256, 512, (3, 3)),
            nn.ReLU(),
            nn.ReflectionPad2d(1),
            nn.Conv2d(512, 512, (3, 3)),
            nn.ReLU(),
            nn.ReflectionPad2d(1),
            nn.Conv2d(512, 512, (3, 3)),
            nn.ReLU(),
            nn.ReflectionPad2d(1),
            nn.Conv2d(512, 512, (3, 3)),
            nn.ReLU(),
            nn.MaxPool2d((2, 2), (2, 2), (0, 0), ceil_mode=True),
            nn.ReflectionPad2d(1),
            nn.Conv2d(512, 512, (3, 3)),
            nn.ReLU(),
            nn.ReflectionPad2d(1),
            nn.Conv2d(512, 512, (3, 3)),
            nn.ReLU(),
            nn.ReflectionPad2d(1),
            nn.Conv2d(512, 512, (3, 3)),
            nn.ReLU(),
            nn.ReflectionPad2d(1),
            nn.Conv2d(512, 512, (3, 3)),
            nn.ReLU(),
        )
        if vgg_state_dict is not None:
            vgg_net.load_state_dict(vgg_state_dict, strict=True)

        children = list(vgg_net.children())
        self.enc_1 = nn.Sequential(*children[:4])
        self.enc_2 = nn.Sequential(*children[4:11])
        self.enc_3 = nn.Sequential(*children[11:18])
        self.enc_4 = nn.Sequential(*children[18:31])
        self.enc_5 = nn.Sequential(*children[31:44])

    def forward(self, x):
        out = {}
        x = self.enc_1(x)
        out["r11"] = x
        x = self.enc_2(x)
        out["r21"] = x
        x = self.enc_3(x)
        out["r31"] = x
        x = self.enc_4(x)
        out["r41"] = x
        x = self.enc_5(x)
        out["r51"] = x
        return out


class RevisionNet(nn.Module):
    def __init__(self, input_nc=6):
        super().__init__()
        self.DownBlock = nn.Sequential(
            nn.ReflectionPad2d(1),
            nn.Conv2d(input_nc, 64, (3, 3)),
            nn.ReLU(),
            nn.ReflectionPad2d(1),
            nn.Conv2d(64, 64, (3, 3), stride=2),
            nn.ReLU(),
        )
        self.resblock = ResnetBlock(64)
        self.UpBlock = nn.Sequential(
            nn.Upsample(scale_factor=2, mode="nearest"),
            nn.ReflectionPad2d(1),
            nn.Conv2d(64, 64, (3, 3)),
            nn.ReLU(),
            nn.ReflectionPad2d(1),
            nn.Conv2d(64, 3, (3, 3)),
        )

    def forward(self, x):
        return self.UpBlock(self.resblock(self.DownBlock(x)))


def tensor_resample(tensor, dst_size, mode="bilinear"):
    return F.interpolate(
        tensor,
        size=dst_size,
        mode=mode,
        align_corners=False if mode == "bilinear" else None,
    )


def laplacian(x):
    low = tensor_resample(
        x, [max(x.shape[2] // 2, 1), max(x.shape[3] // 2, 1)]
    )
    return x - tensor_resample(low, [x.shape[2], x.shape[3]])


def make_laplace_pyramid(x, levels):
    pyramid = []
    current = x
    for _ in range(levels):
        pyramid.append(laplacian(current))
        current = tensor_resample(
            current,
            (max(current.shape[2] // 2, 1), max(current.shape[3] // 2, 1)),
        )
    pyramid.append(current)
    return pyramid


def fold_laplace_pyramid(pyramid):
    current = pyramid[-1]
    for i in range(len(pyramid) - 2, -1, -1):
        current = pyramid[i] + tensor_resample(
            current, (pyramid[i].shape[2], pyramid[i].shape[3])
        )
    return current
