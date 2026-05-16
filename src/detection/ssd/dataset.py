import os
import random
from typing import List, Tuple, Any, Callable

import numpy as np
import torch
import torchvision.transforms.functional as TF
from PIL import Image
from torch.utils.data import Dataset

from . import config as cfg


# ── Transforms ──────────────────────────────────────────────────────────────

class Compose:
    """Chain multiple (image, boxes, labels) transforms."""
    def __init__(self, transforms: List[Callable]) -> None:
        self.transforms = transforms

    def __call__(self, image: Any, boxes: torch.Tensor, labels: torch.Tensor) -> Tuple[Any, torch.Tensor, torch.Tensor]:
        for t in self.transforms:
            image, boxes, labels = t(image, boxes, labels)
        return image, boxes, labels


class ToTensor:
    """Convert PIL Image to float32 tensor in [0, 1]."""
    def __call__(self, image: Image.Image, boxes: torch.Tensor, labels: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        tensor_img = TF.to_tensor(image)     # (C, H, W), float32
        return tensor_img, boxes, labels


class Normalize:
    """Normalize image with ImageNet mean/std."""
    MEAN = [0.485, 0.456, 0.406]
    STD  = [0.229, 0.224, 0.225]

    def __call__(self, image: torch.Tensor, boxes: torch.Tensor, labels: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        image = TF.normalize(image, self.MEAN, self.STD)
        return image, boxes, labels


class LetterBox:
    """Resize image to a square by padding with gray color, preserving aspect ratio."""
    def __init__(self, size: int = 300, fill_color: Tuple[int, int, int] = (114, 114, 114)) -> None:
        self.size = size
        self.fill_color = fill_color

    def __call__(self, image: Image.Image, boxes: torch.Tensor, labels: torch.Tensor) -> Tuple[Image.Image, torch.Tensor, torch.Tensor]:
        w, h = image.size
        
        scale = self.size / max(w, h)
        new_w, new_h = int(w * scale), int(h * scale)
        
        image = TF.resize(image, (new_h, new_w))
        
        new_image = Image.new("RGB", (self.size, self.size), self.fill_color)
        pad_x = (self.size - new_w) // 2
        pad_y = (self.size - new_h) // 2
        
        new_image.paste(image, (pad_x, pad_y))
        
        if len(boxes) > 0:
            boxes[:, [0, 2]] = boxes[:, [0, 2]] * new_w + pad_x
            boxes[:, [1, 3]] = boxes[:, [1, 3]] * new_h + pad_y
            boxes /= self.size
            
        return new_image, boxes, labels


class RandomHorizontalFlip:
    """Flip image and adjust bounding boxes."""
    def __init__(self, p: float = 0.5) -> None:
        self.p = p

    def __call__(self, image: Image.Image, boxes: torch.Tensor, labels: torch.Tensor) -> Tuple[Image.Image, torch.Tensor, torch.Tensor]:
        if random.random() < self.p:
            image = TF.hflip(image)
            if len(boxes) > 0:
                # boxes: (N, 4) in normalized [x1,y1,x2,y2]
                boxes[:, [0, 2]] = 1.0 - boxes[:, [2, 0]]
        return image, boxes, labels


class ColorJitter:
    """Random brightness/contrast/saturation jitter."""
    def __init__(self, brightness: float = 0.2, contrast: float = 0.2, saturation: float = 0.2) -> None:
        self.brightness = brightness
        self.contrast   = contrast
        self.saturation = saturation

    def __call__(self, image: Image.Image, boxes: torch.Tensor, labels: torch.Tensor) -> Tuple[Image.Image, torch.Tensor, torch.Tensor]:
        image = TF.adjust_brightness(image, 1 + random.uniform(-self.brightness, self.brightness))
        image = TF.adjust_contrast(image,   1 + random.uniform(-self.contrast,   self.contrast))
        image = TF.adjust_saturation(image, 1 + random.uniform(-self.saturation, self.saturation))
        return image, boxes, labels


def get_transform(train: bool) -> Compose:
    """Return composed transforms for train or val split."""
    if train:
        return Compose([
            LetterBox(cfg.INPUT_SIZE),
            RandomHorizontalFlip(p=0.5),
            ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
            ToTensor(),
            Normalize(),
        ])
    else:
        return Compose([
            LetterBox(cfg.INPUT_SIZE),
            ToTensor(),
            Normalize(),
        ])


# ── Dataset ─────────────────────────────────────────────────────────────────

class KITTIDataset(Dataset):
    """
    KITTI Object Detection Dataset for SSD training.

    Directory layout expected:
        data/kitti/
            training/
                image_2/   *.png
                label_2/   *.txt
    """

    CLASS_TO_IDX = {cls: idx for idx, cls in enumerate(cfg.CLASSES)}

    def __init__(self, split: str = "training", transforms: Callable = None) -> None:
        self.split      = split
        self.transforms = transforms
        self.image_dir  = os.path.join(cfg.DATA_DIR, split, "image_2")
        self.label_dir  = os.path.join(cfg.DATA_DIR, split, "label_2")

        if not os.path.exists(self.image_dir):
            raise FileNotFoundError(f"Image dir not found: {self.image_dir}")

        self.image_ids = sorted(
            f[:-4] for f in os.listdir(self.image_dir) if f.endswith(".png")
        )

    # ── private helpers ────────────────────────────────────────

    def _parse_label(self, label_path: str, img_w: int, img_h: int) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Parse KITTI label file.

        Returns:
            boxes  (N, 4) float32  – normalized [x1, y1, x2, y2]
            labels (N,)   int64
        """
        boxes, labels = [], []

        if not os.path.exists(label_path):
            return (
                torch.empty((0, 4), dtype=torch.float32),
                torch.empty((0,),   dtype=torch.int64),
            )

        with open(label_path, "r") as f:
            for line in f:
                parts    = line.strip().split()
                cls_name = parts[0]

                if cls_name not in self.CLASS_TO_IDX or cls_name == "DontCare":
                    continue

                x1, y1, x2, y2 = (float(parts[i]) for i in range(4, 8))

                # Normalize to [0, 1]
                x1 /= img_w;  x2 /= img_w
                y1 /= img_h;  y2 /= img_h

                # Clamp & skip degenerate boxes
                x1, y1, x2, y2 = max(0, x1), max(0, y1), min(1, x2), min(1, y2)
                if x2 <= x1 or y2 <= y1:
                    continue

                boxes.append([x1, y1, x2, y2])
                labels.append(self.CLASS_TO_IDX[cls_name])

        if boxes:
            return (
                torch.tensor(boxes,  dtype=torch.float32),
                torch.tensor(labels, dtype=torch.int64),
            )
        return (
            torch.empty((0, 4), dtype=torch.float32),
            torch.empty((0,),   dtype=torch.int64),
        )

    # ── Dataset interface ──────────────────────────────────────

    def __len__(self) -> int:
        return len(self.image_ids)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        img_id     = self.image_ids[idx]
        img_path   = os.path.join(self.image_dir, f"{img_id}.png")
        label_path = os.path.join(self.label_dir,  f"{img_id}.txt")

        image          = Image.open(img_path).convert("RGB")
        img_w, img_h   = image.size
        boxes, labels  = self._parse_label(label_path, img_w, img_h)

        if self.transforms:
            image, boxes, labels = self.transforms(image, boxes, labels)

        return image, boxes, labels


# ── Collate ──────────────────────────────────────────────────────────────────

def collate_fn(batch: List[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]]) -> Tuple[torch.Tensor, List[torch.Tensor], List[torch.Tensor]]:
    """Custom collate: images stacked, boxes/labels kept as lists."""
    images  = torch.stack([item[0] for item in batch])          # (B, C, H, W)
    boxes   = [item[1] for item in batch]                       # list of (Ni, 4)
    labels  = [item[2] for item in batch]                       # list of (Ni,)
    return images, boxes, labels
