"""Dataset wrapper: per-attribute rank masks + the chat-style training prompt."""
from __future__ import annotations

import os
import random

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision.transforms import ColorJitter
from torchvision.transforms.functional import to_tensor

from .attributes import IGNORE_PNG_VALUE
from .messages import build_llm_routed_message

TILT_MAX_DEG = 10.0
TILT_PROB = 0.5


def _rotate_mask(mask: np.ndarray, angle: float) -> np.ndarray:
    """Rotate one (H,W) uint-ish mask; expose corners as IGNORE_PNG_VALUE (255)."""
    m = Image.fromarray(mask.astype(np.int32), mode="I")
    r = m.rotate(angle, resample=Image.NEAREST, expand=False, fillcolor=IGNORE_PNG_VALUE)
    return np.array(r, dtype=np.int64)


class RoadDataset(Dataset):
    def __init__(self, img_dir, attributes_root, split, schema,
                 basic_augment=False, scale_jitter=False, scale_jitter_max=1.0,
                 hflip=True, max_image_pixels=None, ablate_prompt=False):
        self.img_dir = img_dir
        self.schema = schema
        self.mask_dirs = [os.path.join(attributes_root, n, split) for n in schema.names]
        self.files = sorted(os.listdir(img_dir))
        self.basic_augment = basic_augment
        self.scale_jitter = scale_jitter
        self.scale_jitter_max = float(scale_jitter_max)
        self.hflip = bool(hflip)
        self.max_image_pixels = max_image_pixels
        self.ablate_prompt = bool(ablate_prompt)
        self._color_jitter = (
            ColorJitter(brightness=0.3, contrast=0.3, saturation=0.2, hue=0.1)
            if basic_augment else None
        )

    def __len__(self):
        return len(self.files)

    def __getitem__(self, idx):
        filename = self.files[idx]
        image = Image.open(os.path.join(self.img_dir, filename)).convert("RGB")
        # (N, H, W) stack of per-attribute rank maps.
        masks = [
            np.array(Image.open(os.path.join(d, filename)), dtype=np.int64)
            for d in self.mask_dirs
        ]

        if self.basic_augment:
            image = self._color_jitter(image)

        if self.basic_augment and random.random() < TILT_PROB:
            angle = random.uniform(-TILT_MAX_DEG, TILT_MAX_DEG)
            image = image.rotate(angle, resample=Image.BILINEAR, expand=False,
                                 fillcolor=(127, 127, 127))
            masks = [_rotate_mask(m, angle) for m in masks]

        if self.scale_jitter:
            s = random.uniform(0.5, self.scale_jitter_max)
            W, H = image.size
            new_W, new_H = int(round(W * s)), int(round(H * s))
            image = image.resize((new_W, new_H), Image.BILINEAR)
            masks = [
                np.array(Image.fromarray(m.astype(np.int32), mode="I")
                         .resize((new_W, new_H), Image.NEAREST), dtype=np.int64)
                for m in masks
            ]
            budget = self.max_image_pixels if self.max_image_pixels is not None else W * H
            if new_W >= W and new_H >= H and new_W * new_H > budget:
                top = random.randint(0, new_H - H)
                left = random.randint(0, new_W - W)
                image = image.crop((left, top, left + W, top + H))
                masks = [m[top:top + H, left:left + W] for m in masks]

        if self.basic_augment and self.hflip and random.random() < 0.5:
            image = image.transpose(Image.FLIP_LEFT_RIGHT)
            masks = [np.fliplr(m).copy() for m in masks]

        image_tensor = to_tensor(image)
        image_for_message = Image.fromarray(
            (image_tensor.clamp(0.0, 1.0).mul(255.0).byte()
             .permute(1, 2, 0).cpu().numpy())
        )
        stacked = np.stack(masks, axis=0)  # (N, H, W)
        mask = torch.from_numpy(stacked).long()
        # ranks are 0..K-1; 255 corners (and any stray >=255) -> -1 ignore.
        mask[mask >= IGNORE_PNG_VALUE] = -1

        messages = build_llm_routed_message(image_for_message, self.schema,
                                            ablate_prompt=self.ablate_prompt)
        return {"messages": messages, "mask": mask, "image": image_tensor,
                "filename": filename}


class OODImageOnlyDataset(Dataset):
    """Image-only dataset for OOD qualitative samples; mask is an all-ignore placeholder."""

    def __init__(self, img_dir, num_axes, explicit_filenames=None):
        self.img_dir = img_dir
        self.num_axes = int(num_axes)
        self.schema = None  # set by the trainer before use (for the prompt)
        if explicit_filenames is not None:
            self.files = list(explicit_filenames)
        else:
            self.files = sorted(
                f for f in os.listdir(img_dir)
                if f.lower().endswith((".webp", ".jpg", ".jpeg", ".png"))
            )

    def set_schema(self, schema):
        self.schema = schema

    def __len__(self):
        return len(self.files)

    def __getitem__(self, idx):
        filename = self.files[idx]
        image = Image.open(os.path.join(self.img_dir, filename)).convert("RGB")
        h, w = image.size[1], image.size[0]
        mask = torch.full((self.num_axes, h, w), -1, dtype=torch.long)
        messages = build_llm_routed_message(image, self.schema)
        return {"messages": messages, "mask": mask, "image": to_tensor(image),
                "filename": filename}
