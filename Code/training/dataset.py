"""
dataset.py  —  TRAINING-TIME
============================================================
Loads 768×768 JPEGs saved by resize_normalize.py.

What happens here (all IN MEMORY, nothing saved to disk):
  1. Load JPEG
  2. ToTensor()              → [0.0, 1.0]
  3. Scale to [-1, 1]        → image * 2 - 1   (what SDXL VAE expects)
  4. Augmentation            → random flip / rotate / brightness

Why [-1, 1] and not ImageNet normalization?
  SDXL's VAE encoder was trained on images in [-1, 1].
  ImageNet norm (mean/std) is for classification CNNs, not diffusion.
  Using ImageNet norm here would produce garbage reconstructions.

Augmentation is STATELESS — each call to __getitem__ produces a
freshly randomized transform. The original JPEG is never touched.
"""

import random
import math
from pathlib import Path

import torch
import torchvision.transforms.functional as TF
from PIL import Image
from torch.utils.data import Dataset


# ─── Augmentation (inline, no extra file needed) ────────────────────────────

class HoysalaAugment:
    """
    Applied per sample inside __getitem__.
    Input:  float32 tensor (3, H, W) in [-1, 1]
    Output: float32 tensor (3, H, W) in [-1, 1]  (same range, guaranteed)
    """
    def __call__(self, tensor: torch.Tensor) -> torch.Tensor:
        # 1. Horizontal flip
        if random.random() < 0.5:
            tensor = TF.hflip(tensor)

        # 2. Rotation ±12°  (NO 90°/180°, NO vertical flip)
        angle = random.uniform(-12.0, 12.0)
        tensor = TF.rotate(tensor, angle=angle,
                           interpolation=TF.InterpolationMode.BILINEAR,
                           fill=0)

        # 3. Brightness / contrast  (work in [0,1] then back)
        tensor_01 = (tensor + 1.0) / 2.0               # [-1,1] → [0,1]
        tensor_01 = TF.adjust_brightness(
            tensor_01, 1.0 + random.uniform(-0.15, 0.15))
        tensor_01 = TF.adjust_contrast(
            tensor_01, 1.0 + random.uniform(-0.15, 0.15))
        tensor_01 = tensor_01.clamp(0.0, 1.0)
        tensor    = tensor_01 * 2.0 - 1.0               # [0,1] → [-1,1]

        # 4. Slight zoom (0.90 – 1.10)
        _, H, W = tensor.shape
        scale   = random.uniform(0.90, 1.10)
        new_H, new_W = int(H * scale), int(W * scale)

        tensor = TF.resize(tensor, [new_H, new_W],
                           interpolation=TF.InterpolationMode.BILINEAR,
                           antialias=True)
        if scale > 1.0:
            tensor = TF.center_crop(tensor, [H, W])
        else:
            pad_h = (H - new_H) // 2
            pad_w = (W - new_W) // 2
            tensor = TF.pad(tensor,
                            [pad_w, pad_h,
                             W - new_W - pad_w,
                             H - new_H - pad_h],
                            fill=0)

        return tensor.clamp(-1.0, 1.0)


# ─── Dataset ─────────────────────────────────────────────────────────────────

class HoysalaDataset(Dataset):
    """
    Loads processed JPEG images (output of resize_normalize.py).

    __getitem__ pipeline (all in memory):
      JPEG → PIL → ToTensor [0,1] → scale [-1,1] → Augment → return

    Nothing is written to disk. Original JPEGs never change.
    """

    def __init__(self, images_dir: str, augment: bool = True):
        self.paths   = sorted(Path(images_dir).glob("*.jpg"))
        self.augment = HoysalaAugment() if augment else None

        assert len(self.paths) > 0, \
            f"No JPEGs found in {images_dir}. Did you run resize_normalize.py?"
        print(f"[Dataset] {len(self.paths)} images  |  augment={augment}")

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, idx: int) -> torch.Tensor:
        # ── Load JPEG ─────────────────────────────────────────────────────
        img = Image.open(self.paths[idx]).convert("RGB")

        # ── ToTensor: PIL [0,255] → float32 [0,1] ──────────────────────
        tensor = TF.to_tensor(img)              # (3, 768, 768)  float32  [0,1]

        # ── Scale to [-1, 1]  ← what SDXL VAE expects ──────────────────
        tensor = tensor * 2.0 - 1.0             # (3, 768, 768)  float32  [-1,1]

        # ── Augment in memory (never saved) ────────────────────────────
        if self.augment is not None:
            tensor = self.augment(tensor)

        return tensor                            # (3, 768, 768)  float32  [-1,1]
