"""COCO content plus one fixed style image for LapStyle training."""

import os

import cv2
import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision.transforms import RandomCrop


class LapStyleDataset(Dataset):
    def __init__(self, content_root, style_root, load_size, crop_size):
        self.content_root = str(content_root)
        self.style_root = str(style_root)
        self.load_size = int(load_size)
        self.crop_size = int(crop_size)
        self.paths = sorted(
            name
            for name in os.listdir(self.content_root)
            if not name.startswith(".")
        )
        self.crop = RandomCrop(self.crop_size)
        if not self.paths:
            raise FileNotFoundError(f"No content images: {content_root}")
        if not os.path.isfile(self.style_root):
            raise FileNotFoundError(f"No style image: {style_root}")

    @staticmethod
    def _read_rgb(path):
        image = cv2.imread(path)
        if image is None:
            raise FileNotFoundError(path)
        if image.ndim == 2:
            image = cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)
        else:
            image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        return image

    def _prepare(self, image):
        image = Image.fromarray(image).resize(
            (self.load_size, self.load_size), Image.Resampling.BILINEAR
        )
        image = self.crop(image)
        array = np.asarray(image)
        if array.shape[2] > 3:
            array = array[:, :, :3]
        return (
            torch.from_numpy(array.astype(np.float32) / 255.0)
            .permute(2, 0, 1)
            .contiguous()
        )

    def __getitem__(self, index):
        content = self._read_rgb(
            os.path.join(self.content_root, self.paths[index])
        )
        style = self._read_rgb(self.style_root)
        return {
            "ci": self._prepare(content),
            "si": self._prepare(style),
        }

    def __len__(self):
        return len(self.paths)
