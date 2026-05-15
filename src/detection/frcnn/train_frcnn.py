"""
Faster R-CNN training script — local version.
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
    def __init__(self, root: str, split: str = "train", train_ratio: float = 0.80):
        assert split in ("train", "val")
        self.root       = root
        self.split      = split

        image_dir = os.path.join(root, "training", "image_2")
        label_dir = os.path.join(root, "training", "label_2")

        # ── [ĐÃ FIX] ĐỌC TỪ GLOBAL SPLITS ──
        global_splits_dir = os.path.join(PROJECT_ROOT, "data", "kitti", "global_splits")
        if not os.path.exists(global_splits_dir):
            raise FileNotFoundError("Chưa chạy file global_data_split.py!")
            
        split_file = "train_ids.txt" if split == "train" else "val_ids.txt"
        with open(os.path.join(global_splits_dir, split_file), "r") as f:
            split_ids = set([line.strip() for line in f.readlines()])

        all_ids = sorted(
            os.path.splitext(f)[0]
            for f in os.listdir(image_dir)
            if f.endswith(".png") and os.path.splitext(f)[0] in split_ids
        )
        
        if len(all_ids) == 0:
            raise RuntimeError(f"No PNG images found in {image_dir}")

        self.ids       = all_ids
        self.image_dir = image_dir
        self.label_dir = label_dir
        print(f"[KITTIDataset] {split}: {len(self.ids)} samples.")

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, dict]:
        sid = self.ids[idx]
        img = Image.open(os.path.join(self.image_dir, f"{sid}.png")).convert("RGB")
        img_t = TF.to_tensor(img)

        boxes, labels = [], []
        lbl_path = os.path.join(self.label_dir, f"{sid}.txt")
        if os.path.isfile(lbl_path):
            with open(lbl_path) as fh:
                for line in fh:
                    parts = line.strip().split()
                    if len(parts) < 8: continue
                    cls = parts[0]
                    if cls not in CLASS_TO_IDX or cls == "__background__": continue
                    x1, y1, x2, y2 = (float(parts[4]), float(parts[5]), float(parts[6]), float(parts[7]))
                    if x2 <= x1 or y2 <= y1: continue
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
    weights = FasterRCNN_ResNet50_FPN_Weights.COCO_V1 if pretrained else None
    model   = fasterrcnn_resnet50_fpn(weights=weights)
    in_feat = model.roi_heads.box_predictor.cls_score.in_features
    model.roi_heads.box_predictor = FastRCNNPredictor(in_feat, num_classes)
    return model

def train_one_epoch(model, optimizer, loader, device, epoch,
                    warmup_sched=None, warmup_iters=0, global_step=0, print_freq=50):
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

        if warmup_sched is not None and global_step < warmup_iters:
            warmup_sched.step()

        total       += val_loss
        global_step += 1

        if (i + 1) % print_freq == 0 or (i + 1) == n:
            print(f"[Epoch {epoch}] [{i+1}/{n}] Loss: {val_loss:.4f} | Time: {time.time()-t0:.1f}s")

    return total / max(n, 1), global_step

@torch.no_grad()
def validate(model, loader, device, epoch):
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

def load_ckpt(path: str, model, optimizer=None, warmup_sched=None, main_sched=None):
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
    return start, best, gstep

def parse_args():
    parser = argparse.ArgumentParser(description="Train Faster R-CNN on KITTI.")
    parser.add_argument("--data_root", type=str, required=True)
    parser.add_argument("--train_ratio", type=float, default=0.85)
    parser.add_argument("--checkpoint_dir", type=str, default=str(PROJECT_ROOT / "checkpoints" / "frcnn"))
    parser.add_argument("--resume", type=str, default=None)
    parser.add_argument("--epochs",       type=int,   default=20)
    parser.add_argument("--batch_size",   type=int,   default=4)
    parser.add_argument("--lr",           type=float, default=1e-3)
    parser.add_argument("--momentum",     type=float, default=0.9)
    parser.add_argument("--weight_decay", type=float, default=1e-4)
    parser.add_argument("--warmup_epochs",type=int,   default=2)
    parser.add_argument("--optimizer", type=str, default="sgd", choices=["sgd", "adamw"])
    parser.add_argument("--from_scratch", action="store_true")
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--print_freq",  type=int, default=50)
    parser.add_argument("--save_freq",   type=int, default=5)
    parser.add_argument("--device", type=str, default=None, choices=["cuda", "cpu"])
    return parser.parse_args()

def main():
    args = parse_args()
    device = torch.device(args.device if args.device else ("cuda" if torch.cuda.is_available() else "cpu"))
    print(f"[Train] Device: {device}")

    train_ds = KITTIDataset(args.data_root, "train", args.train_ratio)
    val_ds   = KITTIDataset(args.data_root, "val",   args.train_ratio)

    train_loader = DataLoader(
        train_ds, batch_size=args.batch_size, shuffle=True,
        num_workers=args.num_workers, collate_fn=collate_fn, pin_memory=(device.type == "cuda"),
    )
    val_loader = DataLoader(
        val_ds, batch_size=args.batch_size, shuffle=False,
        num_workers=args.num_workers, collate_fn=collate_fn, pin_memory=(device.type == "cuda"),
    )

    pretrained = not args.from_scratch
    model = build_model(NUM_CLASSES, pretrained=pretrained).to(device)

    params = [p for p in model.parameters() if p.requires_grad]
    if args.optimizer == "sgd":
        optimizer = SGD(params, lr=args.lr, momentum=args.momentum, weight_decay=args.weight_decay, nesterov=True)
    else:
        optimizer = AdamW(params, lr=args.lr, weight_decay=args.weight_decay)

    warmup_iters = args.warmup_epochs * len(train_loader)
    warmup_sched = LinearLR(optimizer, start_factor=0.1, end_factor=1.0, total_iters=warmup_iters)
    main_sched   = CosineAnnealingLR(optimizer, T_max=max(args.epochs - args.warmup_epochs, 1), eta_min=args.lr * 0.01)

    start_epoch, best_val, global_step = 0, float("inf"), 0
    if args.resume:
        start_epoch, best_val, global_step = load_ckpt(args.resume, model, optimizer, warmup_sched, main_sched)

    os.makedirs(args.checkpoint_dir, exist_ok=True)
    log_path = os.path.join(args.checkpoint_dir, "train_log.csv")
    log_fh   = open(log_path, "a", newline="")
    writer   = csv.writer(log_fh)
    if not os.path.isfile(log_path):
        writer.writerow(["epoch", "train_loss", "val_loss", "lr"])

    for epoch in range(start_epoch, args.epochs):
        t0 = time.time()
        train_loss, global_step = train_one_epoch(
            model, optimizer, train_loader, device, epoch,
            warmup_sched=warmup_sched if epoch < args.warmup_epochs else None,
            warmup_iters=warmup_iters, global_step=global_step, print_freq=args.print_freq,
        )

        if epoch >= args.warmup_epochs: main_sched.step()

        cur_lr   = optimizer.param_groups[0]["lr"]
        val_loss = validate(model, val_loader, device, epoch)

        print(f"[Epoch {epoch}] Train: {train_loss:.4f} | Val: {val_loss:.4f} | LR: {cur_lr:.6f} | Time: {time.time()-t0:.1f}s")
        writer.writerow([epoch, train_loss, val_loss, cur_lr])
        log_fh.flush()

        state = {
            "epoch": epoch, "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "warmup_sched_state_dict": warmup_sched.state_dict(),
            "main_sched_state_dict": main_sched.state_dict(),
            "train_loss": train_loss, "best_val_loss": best_val, "global_step": global_step,
        }

        save_ckpt(state, args.checkpoint_dir, "frcnn_latest.pth")
        if val_loss < best_val:
            best_val = val_loss
            state["best_val_loss"] = best_val
            save_ckpt(state, args.checkpoint_dir, "frcnn_best.pth")
            print(f"[Epoch {epoch}] New best val loss: {best_val:.4f}")

        if (epoch + 1) % args.save_freq == 0:
            save_ckpt(state, args.checkpoint_dir, f"frcnn_epoch_{epoch:03d}.pth")

    log_fh.close()
    print(f"\n[Train] Done! Best val loss: {best_val:.4f}")

if __name__ == "__main__":
    main()