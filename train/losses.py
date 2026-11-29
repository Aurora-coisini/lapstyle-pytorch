"""LapStyle losses aligned with the PaddlePaddle reference."""

import torch
import torch.nn.functional as F

from network import calc_mean_std


def mean_variance_norm(feat):
    mean, std = calc_mean_std(feat)
    return (feat - mean) / std


def calc_emd_loss(pred, target):
    batch, _, height, width = pred.shape
    pred = pred.reshape(batch, -1, width * height)
    pred_norm = torch.sqrt((pred**2).sum(1).reshape(batch, -1, 1))
    pred = pred.transpose(1, 2)
    target_t = target.reshape(batch, -1, width * height)
    target_norm = torch.sqrt(
        (target**2).sum(1).reshape(batch, 1, -1)
    )
    similarity = torch.bmm(pred, target_t) / pred_norm / target_norm
    return 1.0 - similarity


def calc_style_emd_loss(pred, target):
    cx_m = calc_emd_loss(pred, target)
    m1 = cx_m.min(dim=2).values
    m2 = cx_m.min(dim=1).values
    return torch.max(torch.stack([m1.mean(), m2.mean()]))


def calc_content_relt_loss(pred, target):
    d_m = 1.0
    mx = calc_emd_loss(pred, pred)
    mx = mx / mx.sum(1, keepdim=True)
    my = calc_emd_loss(target, target)
    my = my / my.sum(1, keepdim=True)
    return (
        torch.abs(d_m * (mx - my)).mean()
        * pred.shape[2]
        * pred.shape[3]
    )


def calc_content_loss(pred, target, norm=False):
    if norm:
        pred = mean_variance_norm(pred)
        target = mean_variance_norm(target)
    return F.mse_loss(pred, target)


def calc_style_loss(pred, target):
    pred_mean, pred_std = calc_mean_std(pred)
    target_mean, target_std = calc_mean_std(target)
    return F.mse_loss(pred_mean, target_mean) + F.mse_loss(
        pred_std, target_std
    )


def gan_loss(prediction, target_is_real):
    target = torch.ones_like(prediction) if target_is_real else torch.zeros_like(
        prediction
    )
    return F.binary_cross_entropy_with_logits(prediction, target)
