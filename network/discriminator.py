"""LapStyle patch discriminator with Paddle-compatible state names."""

from collections import OrderedDict

import torch.nn as nn


class LapStyleDiscriminator(nn.Module):
    def __init__(self):
        super().__init__()
        num_layer = 3
        num_channel = 32
        self.head = nn.Sequential(
            OrderedDict(
                [
                    (
                        "conv",
                        nn.Conv2d(
                            3,
                            num_channel,
                            kernel_size=3,
                            stride=1,
                            padding=1,
                        ),
                    ),
                    ("norm", nn.BatchNorm2d(num_channel)),
                    ("LeakyRelu", nn.LeakyReLU(0.2)),
                ]
            )
        )

        self.body = nn.Sequential()
        for i in range(num_layer - 2):
            self.body.add_module(
                f"conv{i + 1}",
                nn.Conv2d(
                    num_channel,
                    num_channel,
                    kernel_size=3,
                    stride=1,
                    padding=1,
                ),
            )
            self.body.add_module(
                f"norm{i + 1}", nn.BatchNorm2d(num_channel)
            )
            self.body.add_module(
                f"LeakyRelu{i + 1}", nn.LeakyReLU(0.2)
            )
        self.tail = nn.Conv2d(
            num_channel, 1, kernel_size=3, stride=1, padding=1
        )

    def forward(self, x):
        return self.tail(self.body(self.head(x)))
