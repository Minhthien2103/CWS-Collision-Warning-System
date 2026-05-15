"""
Dataset loader for KITTI data with CenterNet format
6 Classes: Car, Van, Truck, Pedestrian, Cyclist, Other
"""
import os
os.environ['KMP_DUPLICATE_LIB_OK'] = 'True'

import glob
import math
import numpy as np
import cv2
import torch
from torch.utils.data import Dataset
import torchvision.transforms as transforms

from pathlib import Path
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent.parent


# --- HELPER FUNCTIONS ---
def gaussian_radius(det_size, min_overlap=0.7):
    """Calculate Gaussian kernel radius for heatmap generation"""
    height, width = det_size

    # Enclosing
    a1, b1 = 1, (height + width)
    c1 = width * height * (1 - min_overlap) / (1 + min_overlap)
    sq1 = np.sqrt(b1 ** 2 - 4 * a1 * c1)
    r1 = (b1 + sq1) / 2

    # Cropping
    a2, b2 = 4, 2 * (height + width)
    c2 = (1 - min_overlap) * width * height
    sq2 = np.sqrt(b2 ** 2 - 4 * a2 * c2)
    r2 = (b2 + sq2) / 2

    # Shifting
    a3, b3 = 4 * min_overlap, -2 * min_overlap * (height + width)
    c3 = (min_overlap - 1) * width * height
    sq3 = np.sqrt(b3 ** 2 - 4 * a3 * c3)
    r3 = (b3 + sq3) / 2
    return min(r1, r2, r3)


def gaussian2D(shape, sigma=1):
    """Generate 2D Gaussian kernel"""
    m, n = [(ss - 1.) / 2. for ss in shape]
    y, x = np.ogrid[-m:m+1, -n:n+1]
    
    h = np.exp(-(x * x + y * y) / (2 * sigma * sigma))
    h[h < np.finfo(h.dtype).eps * h.max()] = 0

    return h


def draw_umich_gaussian(heatmap, center, radius, k=1):
    """Draw Gaussian on heatmap (UMich-style)"""
    diameter = 2 * int(radius) + 1
    gaussian = gaussian2D((diameter, diameter), sigma=diameter / 6)
    
    x, y = int(center[0]), int(center[1])
    height, width = heatmap.shape[0:2]
    
    left, right = min(x, int(radius)), min(width - x, int(radius) + 1)
    top, bottom = min(y, int(radius)), min(height - y, int(radius) + 1)
    
    masked_heatmap  = heatmap[y - top:y + bottom, x - left:x + right]
    masked_gaussian = gaussian[int(radius) - top:int(radius) + bottom, int(radius) - left:int(radius) + right]
    
    if min(masked_gaussian.shape) > 0 and min(masked_heatmap.shape) > 0:
        np.maximum(masked_heatmap, masked_gaussian * k, out=masked_heatmap)

    return heatmap


# --- MAIN DATASET CLASS ---
class KittiCenterNetDataset(Dataset):
    """
    KITTI dataset for CenterNet training
    
    Supports 6 classes:
    - 0: Car
    - 1: Van
    - 2: Truck
    - 3: Pedestrian
    - 4: Cyclist
    - 5: Other
    
    Generates ground truth:
    - Heatmap (6 channels, one per class)
    - Width & Height
    - Sub-pixel offsets
    - Mask for regression targets
    """
    
    def __init__(self, root_dir, split='train', input_size=(512, 512), down_ratio=4):
        """
        Args:
            root_dir: Path to KITTI training folder containing image_2 and label_2
            split: 'train' (80%) or 'val' (20%)
            input_size: (H, W) for input images
            down_ratio: Downsampling ratio for output heatmap
        """
        self.root_dir = root_dir
        self.split = split
        self.input_size = input_size
        self.down_ratio = down_ratio
        self.output_size = (input_size[0] // down_ratio, input_size[1] // down_ratio)
        
        self.image_dir = os.path.join(root_dir, 'image_2')
        self.label_dir = os.path.join(root_dir, 'label_2')

        splits_dir = PROJECT_ROOT / "data" / "kitti" / "global_splits"
        split_file = "train_ids.txt" if split == "train" else "val_ids.txt"
        if not (splits_dir / split_file).exists():
            raise FileNotFoundError("Chưa chạy global_data_split.py!")

        with open(splits_dir / split_file, "r") as f:
            split_stems = set(line.strip() for line in f if line.strip())

        all_files = sorted(glob.glob(os.path.join(self.image_dir, '*.png')))
        self.image_files = [
            f for f in all_files
            if os.path.splitext(os.path.basename(f))[0] in split_stems
        ]

        # Image normalization transform
        self.transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225]
            )
        ])
        
        print(f"[DATASET] {split.upper()}: {len(self.image_files)} images from {root_dir}")

    def __len__(self):
        return len(self.image_files)

    def __getitem__(self, idx):
        """
        Get single sample
        
        Returns:
            Dictionary with:
            - 'image': Normalized tensor [3, 512, 512]
            - 'hm': Heatmap [5, 128, 128]
            - 'wh': Width & Height [2, 128, 128]
            - 'reg': Offset [2, 128, 128]
            - 'reg_mask': Regression mask [1, 128, 128]
        """
        img_path = self.image_files[idx]
        base_name = os.path.basename(img_path).replace('.png', '.txt')
        label_path = os.path.join(self.label_dir, base_name)
        
        # 1. Read and preprocess image
        image = cv2.imread(img_path)
        if image is None:
            raise FileNotFoundError(f"Cannot read image: {img_path}")
            
        orig_h, orig_w = image.shape[0], image.shape[1]
        image = cv2.resize(image, (self.input_size[1], self.input_size[0]))
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        
        scale_x = self.input_size[1] / orig_w
        scale_y = self.input_size[0] / orig_h

        # 2. Initialize ground truth tensors
        # 6 classes: Car, Van, Truck, Pedestrian, Cyclist, Other
        hm = np.zeros((6, self.output_size[0], self.output_size[1]), dtype=np.float32)
        wh = np.zeros((2, self.output_size[0], self.output_size[1]), dtype=np.float32)
        reg = np.zeros((2, self.output_size[0], self.output_size[1]), dtype=np.float32)
        reg_mask = np.zeros((1, self.output_size[0], self.output_size[1]), dtype=np.float32)

        # 3. Parse annotations
        if os.path.exists(label_path):
            with open(label_path, 'r') as f:
                for line in f.readlines():
                    parts = line.strip().split(' ')
                    obj_class = parts[0]
                    
                    # Map object class to class ID
                    if obj_class == 'Car':
                        class_id = 0
                    elif obj_class == 'Van':
                        class_id = 1
                    elif obj_class == 'Truck':
                        class_id = 2
                    elif obj_class == 'Pedestrian':
                        class_id = 3
                    elif obj_class == 'Cyclist':
                        class_id = 4
                    elif obj_class in ['Misc', 'DontCare', 'Tram', 'Person_sitting']:
                        class_id = 5
                    else:
                        continue  # Skip invalid classes
                    
                    # Get bounding box coordinates and scale to 512x512
                    try:
                        xmin = float(parts[4]) * scale_x
                        ymin = float(parts[5]) * scale_y
                        xmax = float(parts[6]) * scale_x
                        ymax = float(parts[7]) * scale_y
                    except (ValueError, IndexError):
                        continue
                    
                    # Downsample coordinates to heatmap resolution (128x128)
                    xmin, ymin = xmin / self.down_ratio, ymin / self.down_ratio
                    xmax, ymax = xmax / self.down_ratio, ymax / self.down_ratio
                    
                    h, w = ymax - ymin, xmax - xmin
                    if h > 0 and w > 0:
                        # Precise center (floating point)
                        center_x, center_y = (xmin + xmax) / 2, (ymin + ymax) / 2
                        
                        # Rounded center (integer pixel position)
                        ct_int = np.array([int(center_x), int(center_y)], dtype=np.int32)
                        
                        # Draw 3 types of targets:
                        
                        # A. Gaussian heatmap for center point
                        radius = max(0, int(gaussian_radius((math.ceil(h), math.ceil(w)))))
                        draw_umich_gaussian(hm[class_id], ct_int, radius)
                        
                        # B. Store width & height at center
                        wh[0, ct_int[1], ct_int[0]] = w
                        wh[1, ct_int[1], ct_int[0]] = h
                        
                        # C. Store sub-pixel offset
                        reg[0, ct_int[1], ct_int[0]] = center_x - ct_int[0]
                        reg[1, ct_int[1], ct_int[0]] = center_y - ct_int[1]
                        
                        # D. Mark regression mask at center point
                        reg_mask[0, ct_int[1], ct_int[0]] = 1

        # Transform image
        img_tensor = self.transform(image)
        
        return {
            'image': img_tensor,
            'hm': torch.from_numpy(hm),
            'wh': torch.from_numpy(wh),
            'reg': torch.from_numpy(reg),
            'reg_mask': torch.from_numpy(reg_mask)
        }


if __name__ == '__main__':
    # Test dataset loading
    from config import DATA_DIR
    
    print(f"Loading dataset from: {DATA_DIR}")
    dataset = KittiCenterNetDataset(root_dir=DATA_DIR, split='train')
    
    sample = dataset[0]
    print("\nSample shapes:")
    print(f"  Image: {sample['image'].shape}")
    print(f"  Heatmap: {sample['hm'].shape} (6 classes)")
    print(f"  Width/Height: {sample['wh'].shape}")
    print(f"  Offset: {sample['reg'].shape}")
    print(f"  Mask: {sample['reg_mask'].shape}")