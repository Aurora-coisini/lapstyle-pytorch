"""Training-side PyTorch LapStyle models."""

from collections import OrderedDict

import torch
import torch.nn.functional as F

from network import DecoderNet, Encoder, LapStyleDiscriminator, RevisionNet
from network import fold_laplace_pyramid, make_laplace_pyramid
from train.losses import (
    calc_content_loss,
    calc_content_relt_loss,
    calc_style_emd_loss,
    calc_style_loss,
    gan_loss,
)


def set_requires_grad(nets, requires_grad):
    if not isinstance(nets, (list, tuple)):
        nets = [nets]
    for net in nets:
        for parameter in net.parameters():
            parameter.requires_grad_(requires_grad)


def load_package(path):
    package = torch.load(path, map_location="cpu", weights_only=False)
    if package.get("kind") != "model":
        raise ValueError(f"Expected model package: {path}")
    return package


class _BaseModel:
    content_layers = ("r11", "r21", "r31", "r41", "r51")
    style_layers = ("r11", "r21", "r31", "r41", "r51")

    def __init__(self, content_weight=1.0, style_weight=3.0):
        self.content_weight = content_weight
        self.style_weight = style_weight
        self.nets = OrderedDict()

    def load_weights(self, path):
        package = load_package(path)
        loaded = []
        for name, net in self.nets.items():
            if name in package["nets"]:
                net.load_state_dict(package["nets"][name], strict=True)
                loaded.append(name)
        return loaded

    def save_weight(self, path, source=None):
        package = {
            "format": "lapstyle-pytorch-v1",
            "kind": "model",
            "source": source or "native-pytorch-training",
            "nets": {
                name: net.state_dict() for name, net in self.nets.items()
            },
        }
        torch.save(package, path)
        return package

    def _content_loss(self, pred_features, target_features):
        total = torch.zeros((), device=pred_features["r11"].device)
        for layer in self.content_layers:
            total = total + calc_content_loss(
                pred_features[layer], target_features[layer], norm=True
            )
        return total

    def _style_loss(self, pred_features, style_features):
        total = torch.zeros((), device=pred_features["r11"].device)
        for layer in self.style_layers:
            total = total + calc_style_loss(
                pred_features[layer], style_features[layer]
            )
        return total


class DraftModel(_BaseModel):
    def __init__(
        self,
        vgg_weights=None,
        content_weight=1.0,
        style_weight=3.0,
    ):
        super().__init__(content_weight, style_weight)
        self.net_enc = Encoder()
        if vgg_weights is not None:
            if isinstance(vgg_weights, (str,)):
                vgg_weights = torch.load(
                    vgg_weights, map_location="cpu", weights_only=False
                )["state_dict"]
            self.net_enc.load_state_dict(vgg_weights, strict=True)
        self.net_dec = DecoderNet()
        self.nets = OrderedDict(
            [("net_enc", self.net_enc), ("net_dec", self.net_dec)]
        )
        set_requires_grad(self.net_enc, False)

    def train_step(self, content, style, optimizer):
        self.net_enc.eval()
        self.net_dec.train()
        with torch.no_grad():
            content_features = self.net_enc(content)
            style_features = self.net_enc(style)
        stylized = self.net_dec(content_features, style_features)
        stylized_features = self.net_enc(stylized)

        loss_c = self._content_loss(stylized_features, content_features)
        loss_s = self._style_loss(stylized_features, style_features)

        identity = self.net_dec(content_features, content_features)
        identity_pixel = calc_content_loss(identity, content)
        identity_features = self.net_enc(identity)
        identity_feature = self._content_loss(
            identity_features, content_features
        )
        loss_style_remd = calc_style_emd_loss(
            stylized_features["r31"], style_features["r31"]
        ) + calc_style_emd_loss(
            stylized_features["r41"], style_features["r41"]
        )
        loss_content_relt = calc_content_relt_loss(
            stylized_features["r31"], content_features["r31"]
        ) + calc_content_relt_loss(
            stylized_features["r41"], content_features["r41"]
        )
        loss = (
            loss_c * self.content_weight
            + loss_s * self.style_weight
            + identity_pixel * 50
            + identity_feature
            + loss_style_remd * 10
            + loss_content_relt * 16
        )
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        return {
            "loss_c": loss_c,
            "loss_s": loss_s,
            "l_identity1": identity_pixel,
            "l_identity2": identity_feature,
            "loss_style_remd": loss_style_remd,
            "loss_content_relt": loss_content_relt,
            "loss": loss,
        }


class RevisionModel(_BaseModel):
    def __init__(
        self,
        stage,
        vgg_weights=None,
        content_weight=1.0,
        style_weight=3.0,
    ):
        if stage not in (1, 2):
            raise ValueError("Revision stage must be 1 or 2")
        super().__init__(content_weight, style_weight)
        self.stage = stage
        self.net_enc = Encoder()
        if vgg_weights is not None:
            if isinstance(vgg_weights, str):
                vgg_weights = torch.load(
                    vgg_weights, map_location="cpu", weights_only=False
                )["state_dict"]
            self.net_enc.load_state_dict(vgg_weights, strict=True)
        self.net_dec = DecoderNet()
        set_requires_grad([self.net_enc, self.net_dec], False)

        self.net_rev = RevisionNet()
        if stage == 1:
            set_requires_grad(self.net_rev, True)
            self.nets = OrderedDict(
                [
                    ("net_enc", self.net_enc),
                    ("net_dec", self.net_dec),
                    ("net_rev", self.net_rev),
                ]
            )
        else:
            set_requires_grad(self.net_rev, False)
            self.net_rev_2 = RevisionNet()
            set_requires_grad(self.net_rev_2, True)
            self.nets = OrderedDict(
                [
                    ("net_enc", self.net_enc),
                    ("net_dec", self.net_dec),
                    ("net_rev", self.net_rev),
                    ("net_rev_2", self.net_rev_2),
                ]
            )
        self.netD = LapStyleDiscriminator()
        self.nets["netD"] = self.netD

    @property
    def generator(self):
        return self.net_rev if self.stage == 1 else self.net_rev_2

    def _forward(self, content, style):
        content_pyramid = make_laplace_pyramid(content, self.stage)
        style_pyramid = make_laplace_pyramid(style, self.stage)
        content_pyramid.append(content)
        style_pyramid.append(style)

        content_features = self.net_enc(content_pyramid[-2])
        style_features = self.net_enc(style_pyramid[-2])
        stylized_small = self.net_dec(content_features, style_features)
        stylized_up = F.interpolate(stylized_small, scale_factor=2)
        residual = self.net_rev(
            torch.cat([content_pyramid[-3], stylized_up], dim=1)
        )
        stylized = fold_laplace_pyramid([residual, stylized_small])
        if self.stage == 2:
            stylized_up = F.interpolate(stylized, scale_factor=2)
            residual_2 = self.net_rev_2(
                torch.cat([content_pyramid[-4], stylized_up], dim=1)
            )
            stylized = fold_laplace_pyramid(
                [residual_2, residual, stylized_small]
            )
        return stylized, content_pyramid, style_pyramid

    def train_step(self, content, style, optimizer_g, optimizer_d):
        self.net_enc.eval()
        self.net_dec.train()
        stylized, content_pyramid, style_pyramid = self._forward(
            content, style
        )

        self.netD.train()
        set_requires_grad(self.netD, True)
        optimizer_d.zero_grad(set_to_none=True)
        fake_prediction = self.netD(stylized.detach())
        real_prediction = self.netD(style_pyramid[-1])
        loss_d_fake = gan_loss(fake_prediction, False)
        loss_d_real = gan_loss(real_prediction, True)
        loss_d = (loss_d_fake + loss_d_real) * 0.5
        loss_d.backward()
        optimizer_d.step()

        set_requires_grad(self.netD, False)
        stylized_features = self.net_enc(stylized)
        content_features = self.net_enc(content_pyramid[-1])
        style_features = self.net_enc(style_pyramid[-1])
        loss_c = self._content_loss(stylized_features, content_features)
        loss_s = self._style_loss(stylized_features, style_features)
        if self.stage == 1:
            loss_style_remd = calc_style_emd_loss(
                stylized_features["r31"], style_features["r31"]
            ) + calc_style_emd_loss(
                stylized_features["r41"], style_features["r41"]
            )
            loss_content_relt = calc_content_relt_loss(
                stylized_features["r31"], content_features["r31"]
            ) + calc_content_relt_loss(
                stylized_features["r41"], content_features["r41"]
            )
        else:
            loss_style_remd = calc_style_emd_loss(
                stylized_features["r41"], style_features["r41"]
            )
            loss_content_relt = calc_content_relt_loss(
                stylized_features["r41"], content_features["r41"]
            )
        loss_g_gan = gan_loss(self.netD(stylized), True)
        loss_g = (
            loss_g_gan
            + loss_c * self.content_weight
            + loss_s * self.style_weight
            + loss_style_remd * 10
            + loss_content_relt * 16
        )
        optimizer_g.zero_grad(set_to_none=True)
        loss_g.backward()
        optimizer_g.step()
        return {
            "loss_c": loss_c,
            "loss_s": loss_s,
            "loss_style_remd": loss_style_remd,
            "loss_content_relt": loss_content_relt,
            "loss_gan_G": loss_g_gan,
            "D_fake_loss": loss_d_fake,
            "D_real_loss": loss_d_real,
            "loss": loss_g,
        }
