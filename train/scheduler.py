"""Learning-rate schedules matching the Paddle LapStyle configs."""

import torch


def make_nonlinear_scheduler(optimizer, lr_decay):
    return torch.optim.lr_scheduler.LambdaLR(
        optimizer, lr_lambda=lambda epoch: 1.0 / (1.0 + lr_decay * epoch)
    )
