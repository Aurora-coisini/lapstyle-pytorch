"""PyTorch inference for converted LapStyle weights."""

import argparse
import os
import sys
from pathlib import Path

import cv2 as cv
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from network import (  # noqa: E402
    DecoderNet,
    Encoder,
    RevisionNet,
    fold_laplace_pyramid,
    make_laplace_pyramid,
)


def configure_runtime(device):
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")
    return torch.device(device)


def image_to_tensor(path):
    image = cv.imread(path)
    if image is None:
        raise FileNotFoundError(path)
    if image.ndim == 2:
        image = cv.cvtColor(image, cv.COLOR_GRAY2RGB)
    else:
        image = cv.cvtColor(image, cv.COLOR_BGR2RGB)
    original = image.copy()
    height, width = image.shape[:2]
    resized = np.asarray(
        Image.fromarray(image).resize(
            (512, 512), Image.Resampling.BILINEAR
        )
    )
    if resized.shape[2] > 3:
        resized = resized[:, :, :3]
    tensor = (
        torch.from_numpy(resized.astype(np.float32) / 255.0)
        .permute(2, 0, 1)
        .unsqueeze(0)
    )
    return tensor, original, height, width


def tensor_to_image(tensor):
    array = tensor.detach().cpu().numpy()[0].transpose(1, 2, 0)
    array = np.clip(array, 0.0, 1.0)
    return (array * 255.0).round().astype(np.uint8)


def load_models(weight_path, vgg_path, device):
    checkpoint = torch.load(
        weight_path, map_location="cpu", weights_only=False
    )
    vgg_package = torch.load(vgg_path, map_location="cpu", weights_only=False)
    if checkpoint.get("kind") != "model":
        raise ValueError(f"Expected model checkpoint: {weight_path}")
    if vgg_package.get("kind") != "vgg":
        raise ValueError(f"Expected VGG checkpoint: {vgg_path}")

    encoder = Encoder()
    encoder.load_state_dict(vgg_package["state_dict"], strict=True)
    decoder = DecoderNet()
    revision_256 = RevisionNet()
    revision_512 = RevisionNet()

    encoder.load_state_dict(checkpoint["nets"]["net_enc"], strict=True)
    decoder.load_state_dict(checkpoint["nets"]["net_dec"], strict=True)
    revision_256.load_state_dict(checkpoint["nets"]["net_rev"], strict=True)
    revision_512.load_state_dict(
        checkpoint["nets"]["net_rev_2"], strict=True
    )
    models = (encoder, decoder, revision_256, revision_512)
    for model in models:
        model.to(device).eval()
    return models


def infer(args):
    device = configure_runtime(args.device)
    encoder, decoder, revision_256, revision_512 = load_models(
        args.weights, args.vgg_weights, device
    )
    content, content_rgb, height, width = image_to_tensor(args.content)
    style, style_rgb, _, _ = image_to_tensor(args.style)
    content = content.to(device)
    style = style.to(device)

    content_pyramid = make_laplace_pyramid(content, 2)
    style_pyramid = make_laplace_pyramid(style, 2)
    content_pyramid.append(content)
    style_pyramid.append(style)

    with torch.inference_mode():
        content_features = encoder(content_pyramid[2])
        style_features = encoder(style_pyramid[2])
        draft_128 = decoder(content_features, style_features)
        draft_up_256 = F.interpolate(draft_128, scale_factor=2)
        residual_256 = revision_256(
            torch.cat([content_pyramid[1], draft_up_256], dim=1)
        )
        stylized_256 = fold_laplace_pyramid(
            [residual_256, draft_128]
        )
        stylized_up_512 = F.interpolate(stylized_256, scale_factor=2)
        residual_512 = revision_512(
            torch.cat([content_pyramid[0], stylized_up_512], dim=1)
        )
        stylized_512 = fold_laplace_pyramid(
            [residual_512, residual_256, draft_128]
        )

    output = tensor_to_image(stylized_512)
    output = cv.resize(
        cv.cvtColor(output, cv.COLOR_RGB2BGR),
        (width, height),
        interpolation=cv.INTER_LINEAR,
    )
    os.makedirs(args.output, exist_ok=True)
    cv.imwrite(
        os.path.join(args.output, "content.png"),
        cv.cvtColor(content_rgb, cv.COLOR_RGB2BGR),
    )
    cv.imwrite(
        os.path.join(args.output, "style.png"),
        cv.cvtColor(style_rgb, cv.COLOR_RGB2BGR),
    )
    output_path = os.path.join(args.output, "stylized.png")
    cv.imwrite(output_path, output)
    print(f"Saved: {output_path}")


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--content", required=True)
    parser.add_argument("--style", required=True)
    parser.add_argument("--weights", required=True)
    parser.add_argument("--vgg-weights", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--device", default="cuda")
    return parser.parse_args()


if __name__ == "__main__":
    infer(parse_args())
