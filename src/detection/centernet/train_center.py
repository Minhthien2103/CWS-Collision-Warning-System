"""
CenterNet training script with validation and early stopping
Supports 5 classes: Car, Van, Truck, Pedestrian, Cyclist
"""
import os
os.environ['KMP_DUPLICATE_LIB_OK'] = 'True'

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
import torch.nn.functional as F
import numpy as np
from tqdm import tqdm
import json
from datetime import datetime
import sys

from model import get_model
from src.detection.centernet.dataset_preprocess import KittiCenterNetDataset
from config import (
    DATA_DIR, CHECKPOINT_DIR, NUM_CLASSES, BATCH_SIZE, LEARNING_RATE,
    NUM_EPOCHS, NUM_WORKERS, VAL_INTERVAL, EARLY_STOPPING_PATIENCE, ES_METRIC,
    FOCAL_LOSS_WEIGHT, WH_LOSS_WEIGHT, REG_LOSS_WEIGHT, CLASS_NAMES
)


# EARLY STOPPING CLASS
class EarlyStopping:
    """Early stopping to prevent overfitting"""
    
    def __init__(self, patience=7, verbose=True, metric_name='val_loss', mode='min'):
        """
        Args:
            patience: Number of epochs without improvement before stopping
            verbose: Print messages
            metric_name: Metric to monitor ('val_loss', 'val_map', 'val_miou')
            mode: 'min' for loss (lower is better), 'max' for mAP/mIoU (higher is better)
        """
        self.patience = patience
        self.verbose = verbose
        self.metric_name = metric_name
        self.mode = mode
        self.best_value = float('inf') if mode == 'min' else float('-inf')
        self.epochs_no_improve = 0
        self.should_stop = False
        self.best_epoch = 0
        self.best_weights = None
        
    def step(self, current_value, epoch, model):
        """Update early stopping state"""
        is_improvement = False
        
        if self.mode == 'min':
            is_improvement = current_value < self.best_value
        else:
            is_improvement = current_value > self.best_value
        
        if is_improvement:
            self.best_value = current_value
            self.epochs_no_improve = 0
            self.best_epoch = epoch + 1
            self.best_weights = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            
            if self.verbose:
                print(f"[] Improvement! {self.metric_name} = {current_value:.4f}")
        else:
            self.epochs_no_improve += 1
            
            if self.verbose:
                print(f"[] No improvement. {self.metric_name} hasn't improved for {self.epochs_no_improve}/{self.patience} epochs")
            
            if self.epochs_no_improve >= self.patience:
                self.should_stop = True
                if self.verbose:
                    print(f"\n[] EARLY STOPPING at Epoch {epoch+1}")
                    print(f"    Best: Epoch {self.best_epoch}, {self.metric_name} = {self.best_value:.4f}")
    
    def restore_best_weights(self, model):
        """Restore best model weights"""
        if self.best_weights is not None:
            model.load_state_dict(self.best_weights)
            if self.verbose:
                print(f"[] Restored best weights from Epoch {self.best_epoch}")


# LOSS FUNCTIONS
def focal_loss(pred, gt):
    """Focal loss for heatmap prediction (handles class imbalance)"""
    pred = torch.clamp(pred, min=1e-4, max=1 - 1e-4)
    
    pos_inds = gt.eq(1).float()
    neg_inds = gt.lt(1).float()
    neg_weights = torch.pow(1 - gt, 4)

    pos_loss = torch.log(pred) * torch.pow(1 - pred, 2) * pos_inds
    neg_loss = torch.log(1 - pred) * torch.pow(pred, 2) * neg_weights * neg_inds

    num_pos = pos_inds.float().sum()
    pos_loss = pos_loss.sum()
    neg_loss = neg_loss.sum()

    if num_pos == 0:
        return -neg_loss
    return -(pos_loss + neg_loss) / num_pos


def reg_l1_loss(pred, target, mask):
    """L1 loss for regression targets (size and offset)"""
    mask = mask.expand_as(pred)
    loss = F.l1_loss(pred * mask, target * mask, reduction='sum')
    return loss / (mask.sum() + 1e-4)


# HELPER FUNCTIONS
def compute_iou(bbox1, bbox2):
    """Calculate IoU between two bounding boxes"""
    x1_min, y1_min, x1_max, y1_max = bbox1
    x2_min, y2_min, x2_max, y2_max = bbox2
    
    inter_xmin = max(x1_min, x2_min)
    inter_ymin = max(y1_min, y2_min)
    inter_xmax = min(x1_max, x2_max)
    inter_ymax = min(y1_max, y2_max)
    
    if inter_xmax < inter_xmin or inter_ymax < inter_ymin:
        return 0.0
    
    inter_area = (inter_xmax - inter_xmin) * (inter_ymax - inter_ymin)
    box1_area = (x1_max - x1_min) * (y1_max - y1_min)
    box2_area = (x2_max - x2_min) * (y2_max - y2_min)
    union_area = box1_area + box2_area - inter_area
    
    return inter_area / (union_area + 1e-6)


def decode_predictions(hm, wh, reg, threshold=0.3):
    """Decode model outputs into bounding boxes"""
    batch, cat, height, width = hm.size()
    
    hm_pad = F.pad(hm, (1, 1, 1, 1), mode='constant', value=-1)
    hm_max = F.max_pool2d(hm_pad, kernel_size=3, stride=1, padding=0)
    keep = (hm_max <= hm).float()
    hm_filtered = hm * keep
    
    hm_flat = hm_filtered.view(batch, -1)
    scores, inds = torch.topk(hm_flat, min(100, hm_flat.shape[1]), dim=1)
    
    inds = inds % (height * width)
    ys = (inds.float() / width).float()
    xs = (inds.float() % width).float()
    
    reg = reg.view(batch, 2, -1).permute(0, 2, 1)
    wh = wh.view(batch, 2, -1).permute(0, 2, 1)
    inds_exp = inds.unsqueeze(2).expand(batch, inds.shape[1], 2).long()
    
    reg_k = torch.gather(reg, 1, inds_exp)
    wh_k = torch.gather(wh, 1, inds_exp)
    
    xs = xs + reg_k[:, :, 0]
    ys = ys + reg_k[:, :, 1]
    
    bboxes = torch.zeros(batch, inds.shape[1], 4, device=hm.device)
    bboxes[:, :, 0] = xs - wh_k[:, :, 0] / 2
    bboxes[:, :, 1] = ys - wh_k[:, :, 1] / 2
    bboxes[:, :, 2] = xs + wh_k[:, :, 0] / 2
    bboxes[:, :, 3] = ys + wh_k[:, :, 1] / 2
    
    mask = scores > threshold
    return bboxes[mask], scores[mask]


def calculate_map_and_iou(predictions, ground_truth, iou_threshold=0.5):
    """Calculate mAP and mIoU"""
    if len(predictions) == 0 or len(ground_truth) == 0:
        return 0.0, 0.0
    
    ious = []
    matched_preds = set()
    matched_gts = set()
    
    for pred_idx, pred in enumerate(predictions):
        best_iou = 0.0
        best_gt_idx = -1
        
        for gt_idx, gt in enumerate(ground_truth):
            if gt_idx in matched_gts:
                continue
            iou = compute_iou(pred, gt)
            if iou > best_iou:
                best_iou = iou
                best_gt_idx = gt_idx
        
        if best_iou > iou_threshold and best_gt_idx != -1:
            ious.append(best_iou)
            matched_gts.add(best_gt_idx)
            matched_preds.add(pred_idx)
    
    tp = len(matched_preds)
    fp = len(predictions) - tp
    fn = len(ground_truth) - len(matched_gts)
    
    precision = tp / (tp + fp + 1e-6)
    recall = tp / (tp + fn + 1e-6)
    ap = (precision * recall) / (precision + recall + 1e-6)
    miou = np.mean(ious) if ious else 0.0
    
    return ap, miou


# MAIN TRAINING FUNCTION
def train(val_interval=None, early_stopping_patience=None, es_metric=None):
    """
    Train CenterNet model with validation and early stopping
    
    Args:
        val_interval: Validate every N epochs
        early_stopping_patience: Stop after N epochs without improvement
        es_metric: Metric to monitor ('val_loss', 'val_map', 'val_miou')
    """
    # Use defaults from config if not provided
    if val_interval is None:
        val_interval = VAL_INTERVAL
    if early_stopping_patience is None:
        early_stopping_patience = EARLY_STOPPING_PATIENCE
    if es_metric is None:
        es_metric = ES_METRIC
    
    # Setup device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"\n[*] Device: {device}")

    # Create checkpoint directory
    os.makedirs(CHECKPOINT_DIR, exist_ok=True)

    # Load datasets
    print("[*] Loading datasets...")
    train_dataset = KittiCenterNetDataset(root_dir=DATA_DIR, split='train')
    val_dataset = KittiCenterNetDataset(root_dir=DATA_DIR, split='val')
    
    train_loader = DataLoader(
        train_dataset, 
        batch_size=BATCH_SIZE, 
        shuffle=True, 
        num_workers=NUM_WORKERS,
        pin_memory=True
    )
    val_loader = DataLoader(
        val_dataset, 
        batch_size=BATCH_SIZE, 
        shuffle=False, 
        num_workers=NUM_WORKERS,
        pin_memory=True
    )

    print(f"[] Train: {len(train_dataset)}, Val: {len(val_dataset)}")
    
    # Initialize model
    print(f"[] Initializing CenterNet with {NUM_CLASSES} classes: {CLASS_NAMES}")
    model = get_model(num_classes=NUM_CLASSES, device=device)
    
    # Setup optimizer
    optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)
    
    # Setup early stopping
    es_mode = 'min' if es_metric == 'val_loss' else 'max'
    early_stopping = EarlyStopping(
        patience=early_stopping_patience,
        verbose=True,
        metric_name=es_metric,
        mode=es_mode
    )
    
    # Training history
    history = {
        'train_loss': [],
        'train_hm_loss': [],
        'train_wh_loss': [],
        'train_reg_loss': [],
        'val_loss': [],
        'val_map': [],
        'val_miou': []
    }
    
    best_val_loss = float('inf')
    best_map = 0.0

    print(f"\n[*] Training Configuration:")
    print(f"    Epochs: {NUM_EPOCHS}")
    print(f"    Batch Size: {BATCH_SIZE}")
    print(f"    Learning Rate: {LEARNING_RATE}")
    print(f"    Val Interval: {val_interval}")
    print(f"    Early Stopping: {early_stopping_patience} epochs, monitoring {es_metric}")
    print("[] Starting training...\n")
    
    for epoch in range(NUM_EPOCHS):
        # ===== TRAINING =====
        model.train()
        epoch_loss = 0.0
        epoch_hm_loss = 0.0
        epoch_wh_loss = 0.0
        epoch_reg_loss = 0.0
        
        loop = tqdm(
            train_loader, 
            desc=f'Epoch [{epoch+1}/{NUM_EPOCHS}] TRAIN',
            leave=True
        )
        
        for batch in loop:
            inputs = batch['image'].to(device)
            gt_hm = batch['hm'].to(device)
            gt_wh = batch['wh'].to(device)
            gt_reg = batch['reg'].to(device)
            reg_mask = batch['reg_mask'].to(device)
            
            optimizer.zero_grad()
            
            outputs = model(inputs)
            
            # Calculate losses
            hm_loss = focal_loss(outputs['hm'], gt_hm)
            wh_loss = WH_LOSS_WEIGHT * reg_l1_loss(outputs['wh'], gt_wh, reg_mask)
            reg_loss = REG_LOSS_WEIGHT * reg_l1_loss(outputs['reg'], gt_reg, reg_mask)
            
            loss = FOCAL_LOSS_WEIGHT * hm_loss + wh_loss + reg_loss
            
            loss.backward()
            optimizer.step()
            
            epoch_loss += loss.item()
            epoch_hm_loss += hm_loss.item()
            epoch_wh_loss += wh_loss.item()
            epoch_reg_loss += reg_loss.item()
            
            loop.set_postfix(
                loss=f"{loss.item():.4f}",
                hm=f"{hm_loss.item():.4f}",
                wh=f"{wh_loss.item():.4f}",
                reg=f"{reg_loss.item():.4f}"
            )
        
        avg_train_loss = epoch_loss / len(train_loader)
        avg_hm_loss = epoch_hm_loss / len(train_loader)
        avg_wh_loss = epoch_wh_loss / len(train_loader)
        avg_reg_loss = epoch_reg_loss / len(train_loader)
        
        history['train_loss'].append(avg_train_loss)
        history['train_hm_loss'].append(avg_hm_loss)
        history['train_wh_loss'].append(avg_wh_loss)
        history['train_reg_loss'].append(avg_reg_loss)
        
        # ===== VALIDATION =====
        should_validate = (epoch + 1) % val_interval == 0 or (epoch == NUM_EPOCHS - 1)
        
        if should_validate:
            model.eval()
            val_loss = 0.0
            all_ious = []
            all_aps = []
            
            val_loop = tqdm(
                val_loader,
                desc=f'Epoch [{epoch+1}/{NUM_EPOCHS}] VAL',
                leave=True
            )
            
            with torch.no_grad():
                for batch in val_loop:
                    inputs = batch['image'].to(device)
                    gt_hm = batch['hm'].to(device)
                    gt_wh = batch['wh'].to(device)
                    gt_reg = batch['reg'].to(device)
                    reg_mask = batch['reg_mask'].to(device)
                    
                    outputs = model(inputs)
                    
                    hm_loss_val = focal_loss(outputs['hm'], gt_hm)
                    wh_loss_val = WH_LOSS_WEIGHT * reg_l1_loss(outputs['wh'], gt_wh, reg_mask)
                    reg_loss_val = REG_LOSS_WEIGHT * reg_l1_loss(outputs['reg'], gt_reg, reg_mask)
                    batch_loss = FOCAL_LOSS_WEIGHT * hm_loss_val + wh_loss_val + reg_loss_val
                    
                    val_loss += batch_loss.item()
                    
                    pred_boxes, pred_scores = decode_predictions(
                        outputs['hm'], outputs['wh'], outputs['reg'], threshold=0.3
                    )
                    
                    if len(pred_boxes) > 0:
                        gt_boxes, _ = decode_predictions(
                            gt_hm, gt_wh, gt_reg, threshold=0.3
                        )
                        
                        if len(gt_boxes) > 0:
                            ap, miou = calculate_map_and_iou(
                                pred_boxes.cpu().numpy(),
                                gt_boxes.cpu().numpy(),
                                iou_threshold=0.5
                            )
                            all_aps.append(ap)
                            all_ious.append(miou)
                    
                    val_loop.set_postfix(loss=f"{batch_loss.item():.4f}")
            
            avg_val_loss = val_loss / len(val_loader)
            avg_map = np.mean(all_aps) if all_aps else 0.0
            avg_miou = np.mean(all_ious) if all_ious else 0.0
            
            history['val_loss'].append(avg_val_loss)
            history['val_map'].append(avg_map)
            history['val_miou'].append(avg_miou)
            
            # Print summary
            print(f"\n{'='*80}")
            print(f"EPOCH {epoch+1}/{NUM_EPOCHS} SUMMARY")
            print(f"{'='*80}")
            print(f"Train Loss: {avg_train_loss:.4f} (HM: {avg_hm_loss:.4f}, WH: {avg_wh_loss:.4f}, Reg: {avg_reg_loss:.4f})")
            print(f"Val Loss: {avg_val_loss:.4f}")
            print(f"Val mAP: {avg_map:.4f} | Val mIoU: {avg_miou:.4f}")
            print(f"{'='*80}\n")
            
            # Save best models
            if avg_val_loss < best_val_loss:
                best_val_loss = avg_val_loss
                best_loss_path = os.path.join(CHECKPOINT_DIR, 'centernet_best_loss.pth')
                torch.save(model.state_dict(), best_loss_path)
                print(f"[] Saved best loss model: {best_loss_path}")
            
            if avg_map > best_map:
                best_map = avg_map
                best_map_path = os.path.join(CHECKPOINT_DIR, 'centernet_best_map.pth')
                torch.save(model.state_dict(), best_map_path)
                print(f"[] Saved best mAP model: {best_map_path}")
            
            # Check early stopping
            metric_value = {
                'val_loss': avg_val_loss,
                'val_map': avg_map,
                'val_miou': avg_miou
            }[es_metric]
            
            early_stopping.step(metric_value, epoch, model)
            
            if early_stopping.should_stop:
                print(f"\n[] Training stopped at epoch {epoch+1}")
                break
        else:
            print(f"[] Epoch {epoch+1}: Skip validation")
        
        # Save periodic checkpoints
        if (epoch + 1) % 5 == 0:
            ckpt_path = os.path.join(CHECKPOINT_DIR, f'centernet_epoch_{epoch+1}.pth')
            torch.save(model.state_dict(), ckpt_path)
            print(f"[] Checkpoint saved: {ckpt_path}")

    # ===== FINALIZATION =====
    if early_stopping.best_weights is not None:
        early_stopping.restore_best_weights(model)
        best_weights_path = os.path.join(CHECKPOINT_DIR, 'centernet_best_weights.pth')
        torch.save(model.state_dict(), best_weights_path)
        print(f"\n[] Saved best weights: {best_weights_path}")
    
    # Save final model
    final_path = os.path.join(CHECKPOINT_DIR, 'centernet_final.pth')
    torch.save(model.state_dict(), final_path)
    print(f"[] Saved final model: {final_path}")
    
    # Save training history
    history_file = os.path.join(
        CHECKPOINT_DIR,
        f'training_history_{datetime.now().strftime("%Y%m%d_%H%M%S")}.json'
    )
    with open(history_file, 'w') as f:
        json.dump(history, f, indent=4)
    print(f"[] Saved training history: {history_file}")
    
    print("\n[] TRAINING COMPLETE!")
    print(f"\n[Summary Statistics:]")
    print(f"  Total Epochs: {len(history['train_loss'])}")
    print(f"  Best Val Loss: {min(history['val_loss']):.4f}")
    print(f"  Best Val mAP: {max(history['val_map']):.4f}")
    print(f"  Best Val mIoU: {max(history['val_miou']):.4f}")
    
    return history


if __name__ == '__main__':
    print("\n" + "="*80)
    print("CENTERNET TRAINING SCRIPT")
    print("Classes: Car, Van, Truck, Pedestrian, Cyclist, Other")
    print("="*80)
    
    # Start training
    history = train(
        val_interval=VAL_INTERVAL,
        early_stopping_patience=EARLY_STOPPING_PATIENCE,
        es_metric=ES_METRIC
    )