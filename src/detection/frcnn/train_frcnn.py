"""
Faster R-CNN training script — local version.

Ported from src/detection/frcnn/train_frcnn_colab.ipynb.
All hyperparameters are exposed via argparse so the script can be run
from the terminal without modifying source code.

Usage (from project root)
--------------------------
    python src/detection/frcnn/train_frcnn.py \
        --data_root    data/kitti \
        --checkpoint_dir checkpoints/frcnn \
        --epochs       20 \
        --batch_size   4

Resume from checkpoint
-----------------------
    python src/detection/frcnn/train_frcnn.py \
        --data_root    data/kitti \
        --checkpoint_dir checkpoints/frcnn \
        --resume       checkpoints/frcnn/frcnn_latest.pth

KITTI data layout expected
--------------------------
    <data_root>/
        training/
            image_2/   *.png
            label_2/   *.txt
"""

import argparse
import csv
import math
import os
import sys
import time
from pathlib import Path
from typing import Tuple

import numpy as np
import torch
import torchvision.transforms.functional as TF
from PIL import Image
from torch.optim import SGD, AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR, LinearLR
from torch.utils.data import DataLoader, Dataset
from torchvision.models.detection import (
    fasterrcnn_resnet50_fpn,
    FasterRCNN_ResNet50_FPN_Weights,
)
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.append(str(PROJECT_ROOT))

KITTI_CLASSES = [
    "__background__",  # 0
    "Car",             # 1
    "Van",             # 2
    "Truck",           # 3
    "Pedestrian",      # 4
    "Cyclist",         # 5
]
CLASS_TO_IDX = {cls: idx for idx, cls in enumerate(KITTI_CLASSES)}
NUM_CLASSES   = len(KITTI_CLASSES)  

class KITTIDataset(Dataset):
    """
    KITTI object-detection dataset with a deterministic train/val split.

    Parameters
    ----------
    root        : path that contains training/image_2/ and training/label_2/
    split       : "train" | "val"
    train_ratio : fraction of samples used for training (default 0.85)
    """

    def __init__(self, root: str, split: str = "train",
                 train_ratio: float = 0.85):
        assert split in ("train", "val")
        self.root       = root
        self.split      = split

        image_dir = os.path.join(root, "training", "image_2")
        label_dir = os.path.join(root, "training", "label_2")

        if not os.path.isdir(image_dir):
            raise FileNotFoundError(f"Image directory not found: {image_dir}")

        all_ids = sorted(
            os.path.splitext(f)[0]
            for f in os.listdir(image_dir)
            if f.endswith(".png")
        )
        if len(all_ids) == 0:
            raise RuntimeError(f"No PNG images found in {image_dir}")

        cut = int(len(all_ids) * train_ratio)
        self.ids       = all_ids[:cut] if split == "train" else all_ids[cut:]
        self.image_dir = image_dir
        self.label_dir = label_dir
        print(f"[KITTIDataset] {split}: {len(self.ids)} samples.")

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, dict]:
        sid = self.ids[idx]

        # Load image → RGB float tensor
        img = Image.open(os.path.join(self.image_dir, f"{sid}.png")).convert("RGB")
        img_t = TF.to_tensor(img)

        # Parse KITTI label file
        boxes, labels = [], []
        lbl_path = os.path.join(self.label_dir, f"{sid}.txt")
        if os.path.isfile(lbl_path):
            with open(lbl_path) as fh:
                for line in fh:
                    parts = line.strip().split()
                    if len(parts) < 8:
                        continue
                    cls = parts[0]
                    if cls not in CLASS_TO_IDX or cls == "__background__":
                        continue
                    x1, y1, x2, y2 = (float(parts[4]), float(parts[5]),
                                       float(parts[6]), float(parts[7]))
                    if x2 <= x1 or y2 <= y1:
                        continue
                    boxes.append([x1, y1, x2, y2])
                    labels.append(CLASS_TO_IDX[cls])

        if len(boxes) == 0:
            boxes_t  = torch.zeros((0, 4), dtype=torch.float32)
            labels_t = torch.zeros((0,),   dtype=torch.int64)
        else:
            boxes_t  = torch.tensor(boxes,  dtype=torch.float32)
            labels_t = torch.tensor(labels, dtype=torch.int64)

        target = {
            "boxes":    boxes_t,
            "labels":   labels_t,
            "image_id": torch.tensor([int(sid)]),
        }
        return img_t, target


def collate_fn(batch):
    images, targets = zip(*batch)
    return list(images), list(targets)


def build_model(num_classes: int, pretrained: bool = True) -> torch.nn.Module:
    """Build Faster R-CNN ResNet-50 FPN with a custom classification head."""
    weights = FasterRCNN_ResNet50_FPN_Weights.COCO_V1 if pretrained else None
    model   = fasterrcnn_resnet50_fpn(weights=weights)
    in_feat = model.roi_heads.box_predictor.cls_score.in_features
    model.roi_heads.box_predictor = FastRCNNPredictor(in_feat, num_classes)
    return model


# Training helpers

def train_one_epoch(model, optimizer, loader, device, epoch,
                    warmup_sched=None, warmup_iters=0, global_step=0,
                    print_freq=50):
    """Run one training epoch. Returns (avg_loss, updated_global_step)."""
    model.train()
    total, n = 0.0, len(loader)
    t0 = time.time()

    for i, (images, targets) in enumerate(loader):
        images  = [img.to(device) for img in images]
        targets = [{k: v.to(device) for k, v in t.items()} for t in targets]

        loss_dict = model(images, targets)
        losses    = sum(loss_dict.values())
        val_loss  = losses.item()

        if not math.isfinite(val_loss):
            print(f"[Epoch {epoch}] Batch {i}: NaN/Inf loss — skipping.")
            optimizer.zero_grad()
            continue

        optimizer.zero_grad()
        losses.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()

        # Step warmup scheduler per-iteration 
        if warmup_sched is not None and global_step < warmup_iters:
            warmup_sched.step()

        total       += val_loss
        global_step += 1

        if (i + 1) % print_freq == 0 or (i + 1) == n:
            print(f"[Epoch {epoch}] [{i+1}/{n}] Loss: {val_loss:.4f} | "
                  f"Time: {time.time()-t0:.1f}s")

    return total / max(n, 1), global_step


@torch.no_grad()
def validate(model, loader, device, epoch):
    """Compute average validation loss (model kept in train mode to get losses)."""
    model.train()
    total, n = 0.0, len(loader)
    for images, targets in loader:
        images  = [img.to(device) for img in images]
        targets = [{k: v.to(device) for k, v in t.items()} for t in targets]
        loss_dict = model(images, targets)
        total += sum(loss_dict.values()).item()
    avg = total / max(n, 1)
    print(f"[Epoch {epoch}] Val loss: {avg:.4f}")
    return avg

def save_ckpt(state: dict, directory: str, filename: str):
    os.makedirs(directory, exist_ok=True)
    path = os.path.join(directory, filename)
    torch.save(state, path)
    print(f"[Checkpoint] Saved: {path}")


def load_ckpt(path: str, model, optimizer=None,
              warmup_sched=None, main_sched=None):
    """
    Load checkpoint and return (start_epoch, best_val_loss, global_step).
    Restores warmup_sched and main_sched states separately because both are
    stepped manually (not via SequentialLR).
    """
    print(f"[Checkpoint] Loading: {path}")
    ckpt = torch.load(path, map_location="cpu", weights_only=True)
    model.load_state_dict(ckpt["model_state_dict"])
    if optimizer and "optimizer_state_dict" in ckpt:
        optimizer.load_state_dict(ckpt["optimizer_state_dict"])
    if warmup_sched and "warmup_sched_state_dict" in ckpt:
        warmup_sched.load_state_dict(ckpt["warmup_sched_state_dict"])
    if main_sched and "main_sched_state_dict" in ckpt:
        main_sched.load_state_dict(ckpt["main_sched_state_dict"])
    start = ckpt.get("epoch", 0) + 1
    best  = ckpt.get("best_val_loss", float("inf"))
    gstep = ckpt.get("global_step", 0)
    print(f"[Checkpoint] Resumed from epoch {start-1}. Best val loss: {best:.4f}")
    return start, best, gstep

# Argument parser

def parse_args():
    parser = argparse.ArgumentParser(
        description="Train Faster R-CNN on KITTI."
    )
    # Data
    parser.add_argument(
        "--data_root", type=str, required=True,
        help="Root path of KITTI dataset.",
    )
    parser.add_argument(
        "--train_ratio", type=float, default=0.85,
        help="Fraction of data used for training (default: 0.85).",
    )
    # Checkpoints
    parser.add_argument(
        "--checkpoint_dir", type=str,
        default=str(PROJECT_ROOT / "checkpoints" / "frcnn"),
        help="Directory where checkpoints are saved.",
    )
    parser.add_argument(
        "--resume", type=str, default=None,
        help="Path to a checkpoint to resume training from.",
    )
    # Training
    parser.add_argument("--epochs",       type=int,   default=20)
    parser.add_argument("--batch_size",   type=int,   default=4)
    parser.add_argument("--lr",           type=float, default=1e-3)
    parser.add_argument("--momentum",     type=float, default=0.9)
    parser.add_argument("--weight_decay", type=float, default=1e-4)
    parser.add_argument("--warmup_epochs",type=int,   default=2)
    parser.add_argument(
        "--optimizer", type=str, default="sgd", choices=["sgd", "adamw"],
        help="Optimizer to use (default: sgd).",
    )
    parser.add_argument(
        "--from_scratch", action="store_true",
        help="Train without ImageNet/COCO pre-trained weights.",
    )
    # Misc
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--print_freq",  type=int, default=50)
    parser.add_argument("--save_freq",   type=int, default=5,
                        help="Save a periodic checkpoint every N epochs.")
    parser.add_argument(
        "--device", type=str, default=None, choices=["cuda", "cpu"],
        help="Device (default: auto-detect).",
    )
    return parser.parse_args()


def main():
    args = parse_args()

    if args.device:
        device = torch.device(args.device)
    else:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[Train] Device: {device}")

    train_ds = KITTIDataset(args.data_root, "train", args.train_ratio)
    val_ds   = KITTIDataset(args.data_root, "val",   args.train_ratio)

    train_loader = DataLoader(
        train_ds, batch_size=args.batch_size, shuffle=True,
        num_workers=args.num_workers, collate_fn=collate_fn,
        pin_memory=(device.type == "cuda"),
    )
    val_loader = DataLoader(
        val_ds, batch_size=args.batch_size, shuffle=False,
        num_workers=args.num_workers, collate_fn=collate_fn,
        pin_memory=(device.type == "cuda"),
    )

    pretrained = not args.from_scratch
    model = build_model(NUM_CLASSES, pretrained=pretrained)
    model.to(device)
    print(f"[Train] Parameters: {sum(p.numel() for p in model.parameters()):,}")

    params = [p for p in model.parameters() if p.requires_grad]
    if args.optimizer == "sgd":
        optimizer = SGD(params, lr=args.lr, momentum=args.momentum,
                        weight_decay=args.weight_decay, nesterov=True)
    else:
        optimizer = AdamW(params, lr=args.lr, weight_decay=args.weight_decay)

    warmup_iters = args.warmup_epochs * len(train_loader)
    # warmup_sched is stepped per-iteration inside train_one_epoch
    warmup_sched = LinearLR(optimizer, start_factor=0.1, end_factor=1.0,
                             total_iters=warmup_iters)
    # main_sched is stepped per-epoch after warmup finishes
    main_sched   = CosineAnnealingLR(optimizer,
                                     T_max=max(args.epochs - args.warmup_epochs, 1),
                                     eta_min=args.lr * 0.01)
    # Note: SequentialLR removed — both schedulers are stepped manually
    # to avoid double-stepping during the warmup phase.

    start_epoch, best_val, global_step = 0, float("inf"), 0
    if args.resume:
        start_epoch, best_val, global_step = load_ckpt(
            args.resume, model, optimizer, warmup_sched, main_sched
        )

    os.makedirs(args.checkpoint_dir, exist_ok=True)
    log_path = os.path.join(args.checkpoint_dir, "train_log.csv")
    log_new  = not os.path.isfile(log_path)
    log_fh   = open(log_path, "a", newline="")
    writer   = csv.writer(log_fh)
    if log_new:
        writer.writerow(["epoch", "train_loss", "val_loss", "lr"])

    print(f"\n[Train] Epochs {start_epoch} → {args.epochs - 1}")
    print(f"[Train] Checkpoint dir: {args.checkpoint_dir}")

    for epoch in range(start_epoch, args.epochs):
        t0 = time.time()

        train_loss, global_step = train_one_epoch(
            model, optimizer, train_loader, device, epoch,
            warmup_sched=warmup_sched if epoch < args.warmup_epochs else None,
            warmup_iters=warmup_iters,
            global_step=global_step,
            print_freq=args.print_freq,
        )

        if epoch >= args.warmup_epochs:
            main_sched.step()

        cur_lr   = optimizer.param_groups[0]["lr"]
        val_loss = validate(model, val_loader, device, epoch)

        print(f"[Epoch {epoch}] Train: {train_loss:.4f} | Val: {val_loss:.4f} | "
              f"LR: {cur_lr:.6f} | Time: {time.time()-t0:.1f}s")

        # Log to CSV
        writer.writerow([epoch, train_loss, val_loss, cur_lr])
        log_fh.flush()

        # Build checkpoint state
        state = {
            "epoch":                    epoch,
            "model_state_dict":         model.state_dict(),
            "optimizer_state_dict":     optimizer.state_dict(),
            "warmup_sched_state_dict":  warmup_sched.state_dict(),
            "main_sched_state_dict":    main_sched.state_dict(),
            "train_loss":               train_loss,
            "best_val_loss":            best_val,
            "global_step":              global_step,
        }

        # Always save latest checkpoint
        save_ckpt(state, args.checkpoint_dir, "frcnn_latest.pth")

        # Save best checkpoint
        if val_loss < best_val:
            best_val = val_loss
            state["best_val_loss"] = best_val
            save_ckpt(state, args.checkpoint_dir, "frcnn_best.pth")
            print(f"[Epoch {epoch}] New best val loss: {best_val:.4f}")

        # Periodic checkpoint every save_freq epochs
        if (epoch + 1) % args.save_freq == 0:
            save_ckpt(state, args.checkpoint_dir, f"frcnn_epoch_{epoch:03d}.pth")

    log_fh.close()
    print("\n[Train] Done!")
    print(f"[Train] Best val loss: {best_val:.4f}")
    print(f"[Train] Checkpoints saved to: {args.checkpoint_dir}")


if __name__ == "__main__":
    main()
