"""
Usage (chạy từ project root):
    python -m src.detection.ssd.train_ssd [--resume]
"""

import argparse
import os
import re
import sys
from pathlib import Path
from typing import Optional

import torch
from torch.utils.data import DataLoader, Subset
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from . import config as cfg
from .dataset import KITTIDataset, collate_fn, get_transform
from .loss import MultiBoxLoss
from .model import get_model

CKPT_DIR = PROJECT_ROOT / "checkpoints" / "ssd"
LOG_DIR  = PROJECT_ROOT / "logs"

def get_latest_checkpoint(ckpt_dir: Path) -> Optional[Path]:
    files = list(ckpt_dir.glob("ssd_epoch_*.pth"))
    if files:
        files.sort(key=lambda p: int(re.search(r"ssd_epoch_(\d+)\.pth", p.name).group(1)))
        return files[-1]
    others = [f for f in ckpt_dir.glob("*.pth") if "best" not in f.name]
    return max(others, key=lambda p: p.stat().st_mtime) if others else None

def evaluate(model: torch.nn.Module, criterion: torch.nn.Module, data_loader: DataLoader, device: torch.device) -> float:
    model.eval()
    total = 0.0
    with torch.no_grad():
        for images, boxes, labels in tqdm(data_loader, desc="Validating", leave=False):
            images = images.to(device)
            loss   = criterion(model(images), boxes, labels)
            total += loss.item()
    model.train()
    return total / len(data_loader)

def train_one_epoch(model, criterion, optimizer, data_loader, device, epoch, scaler):
    model.train()
    epoch_loss = 0.0
    pbar = tqdm(data_loader, desc=f"Epoch [{epoch+1}/{cfg.EPOCHS}]")
    
    for images, boxes, labels in pbar:
        images = images.to(device)
        optimizer.zero_grad()
        
        with torch.amp.autocast(device_type=device.type, enabled=(device.type == "cuda")):
            loss = criterion(model(images), boxes, labels)
            
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.GRAD_CLIP)
        scaler.step(optimizer)
        scaler.update()
        
        epoch_loss += loss.item()
        pbar.set_postfix(loss=f"{loss.item():.4f}")
        
    return epoch_loss / len(data_loader)

def main(resume: bool = False) -> None:
    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    LOG_DIR.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device : {device}")

    # ── [ĐÃ FIX] ĐỌC DATA TỪ GLOBAL SPLITS THAY VÌ TỰ CHIA ──
    splits_dir = PROJECT_ROOT / "data" / "kitti" / "global_splits"
    if not splits_dir.exists():
        raise FileNotFoundError(f"Không tìm thấy thư mục {splits_dir}. Anh chạy file global_data_split.py trước nha!")

    with open(splits_dir / "train_ids.txt", "r") as f:
        train_ids = set([line.strip() for line in f.readlines() if line.strip()])
    with open(splits_dir / "val_ids.txt", "r") as f:
        val_ids = set([line.strip() for line in f.readlines() if line.strip()])

    full_dataset = KITTIDataset(split="training", transforms=None)

    train_indices = [i for i, img_id in enumerate(full_dataset.image_ids) if img_id in train_ids]
    val_indices   = [i for i, img_id in enumerate(full_dataset.image_ids) if img_id in val_ids]

    train_base = KITTIDataset(split="training", transforms=get_transform(train=True))
    val_base   = KITTIDataset(split="training", transforms=get_transform(train=False))
    
    train_set  = Subset(train_base, train_indices)
    val_set    = Subset(val_base, val_indices)

    num_workers  = 0 if os.name == "nt" else cfg.NUM_WORKERS
    loader_kw    = dict(batch_size=cfg.BATCH_SIZE, collate_fn=collate_fn,
                        num_workers=num_workers, pin_memory=(device.type == "cuda"))
    train_loader = DataLoader(train_set, shuffle=True,  **loader_kw)
    val_loader   = DataLoader(val_set,   shuffle=False, **loader_kw)

    model     = get_model(cfg.NUM_CLASSES).to(device)
    criterion = MultiBoxLoss(cfg.NUM_CLASSES, device=device)

    params    = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.SGD(params, lr=cfg.LR, momentum=cfg.MOMENTUM, weight_decay=cfg.WEIGHT_DECAY)
    warmup_scheduler = torch.optim.lr_scheduler.LinearLR(optimizer, start_factor=0.1, total_iters=cfg.WARMUP_EPOCHS)
    main_scheduler = torch.optim.lr_scheduler.MultiStepLR(optimizer, milestones=cfg.LR_MILESTONES, gamma=cfg.LR_GAMMA)
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda"))

    start_epoch   = 0
    best_val_loss = float("inf")

    if resume:
        ckpt_path = get_latest_checkpoint(CKPT_DIR)
        if ckpt_path:
            ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
            model.load_state_dict(ckpt["model_state_dict"], strict=False)
            optimizer.load_state_dict(ckpt["optimizer_state_dict"])
            start_epoch   = ckpt["epoch"] + 1
            best_val_loss = ckpt.get("best_val_loss", float("inf"))

    log_path = LOG_DIR / "ssd_train_log.csv"
    if not log_path.exists() or start_epoch == 0:
        log_path.write_text("epoch,train_loss,val_loss,lr\n")

    for epoch in range(start_epoch, cfg.EPOCHS):
        avg_train = train_one_epoch(model, criterion, optimizer, train_loader, device, epoch, scaler)
        if epoch < cfg.WARMUP_EPOCHS: warmup_scheduler.step()
        else: main_scheduler.step()
        
        current_lr = optimizer.param_groups[0]["lr"]
        val_loss = evaluate(model, criterion, val_loader, device)

        with open(log_path, "a") as f:
            f.write(f"{epoch+1},{avg_train:.4f},{val_loss:.4f},{current_lr:.6f}\n")

        ckpt_data = dict(epoch=epoch, model_state_dict=model.state_dict(), optimizer_state_dict=optimizer.state_dict(),
                         scaler_state_dict=scaler.state_dict(), train_loss=avg_train, val_loss=val_loss, best_val_loss=best_val_loss)

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            ckpt_data["best_val_loss"] = best_val_loss
            torch.save(ckpt_data, CKPT_DIR / "ssd_best.pth")

        torch.save(ckpt_data, CKPT_DIR / f"ssd_epoch_{epoch+1:03d}.pth")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train SSD300 on KITTI (CWS repo)")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    main(resume=args.resume)
