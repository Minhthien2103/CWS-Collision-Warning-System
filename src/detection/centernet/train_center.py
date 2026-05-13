"""
CenterNet training script with:
  - Global split Train/Val
  - Grid search over 3 configs
  - Validation with mAP, mIoU, and Distance MAE
"""
import os
os.environ['KMP_DUPLICATE_LIB_OK'] = 'True'

import sys

_PROJECT_ROOT = os.path.abspath(
    os.path.join(os.path.dirname(__file__), '..', '..', '..')
)
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

import random
import json
import glob
from copy import deepcopy
from datetime import datetime

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset
from tqdm import tqdm

import warnings
warnings.filterwarnings("ignore")

from src.detection.centernet.model import get_model
from src.detection.centernet.dataset_preprocess import KittiCenterNetDataset
from src.detection.centernet.centernet_eval import evaluate_centernet_model
from src.evaluation.plotter import plot_all
from src.detection.centernet.config import (
    DATA_DIR, CHECKPOINT_DIR, NUM_CLASSES, NUM_EPOCHS, NUM_WORKERS,
    VAL_INTERVAL, EARLY_STOPPING_PATIENCE, ES_METRIC, CLASS_NAMES, CALIB_DIR
)

GRID_CONFIGS = [
    {
        'name':         'Config_A_Balanced',
        'lr':           1.25e-4,
        'batch_size':   4,
        'focal_w':      1.0,
        'wh_w':         0.1,
        'reg_w':        1.0,
        'description':  'Balanced baseline — good starting point for all metrics',
    },
    {
        'name':         'Config_B_DetectionFocused',
        'lr':           2e-4,
        'batch_size':   8,
        'focal_w':      2.0,
        'wh_w':         0.1,
        'reg_w':        0.5,
        'description':  'Higher focal weight + larger lr → better mAP & mIoU',
    },
    {
        'name':         'Config_C_RegressionFocused',
        'lr':           5e-5,
        'batch_size':   4,
        'focal_w':      1.0,
        'wh_w':         0.5,
        'reg_w':        2.0,
        'description':  'Heavier wh/reg weights + low lr → lower Distance MAE',
    },
]

class EarlyStopping:
    def __init__(self, patience=7, metric_name='val_loss', mode='min'):
        self.patience         = patience
        self.metric_name      = metric_name
        self.mode             = mode
        self.best_value       = float('inf') if mode == 'min' else float('-inf')
        self.epochs_no_improve = 0
        self.should_stop      = False
        self.best_epoch       = 0
        self.best_weights     = None

    def step(self, current_value, epoch, model):
        is_improvement = (current_value < self.best_value if self.mode == 'min' else current_value > self.best_value)
        if is_improvement:
            self.best_value        = current_value
            self.epochs_no_improve = 0
            self.best_epoch        = epoch + 1
            self.best_weights      = {k: v.cpu().clone() for k, v in model.state_dict().items()}
        else:
            self.epochs_no_improve += 1
            if self.epochs_no_improve >= self.patience:
                self.should_stop = True

    def restore_best_weights(self, model):
        if self.best_weights is not None:
            model.load_state_dict(self.best_weights)

def focal_loss(pred, gt):
    pred = torch.clamp(pred, min=1e-4, max=1 - 1e-4)
    pos_inds     = gt.eq(1).float()
    neg_inds     = gt.lt(1).float()
    neg_weights  = torch.pow(1 - gt, 4)
    pos_loss     = torch.log(pred) * torch.pow(1 - pred, 2) * pos_inds
    neg_loss     = torch.log(1 - pred) * torch.pow(pred, 2) * neg_weights * neg_inds
    num_pos      = pos_inds.float().sum()
    if num_pos == 0: return -neg_loss.sum()
    return -(pos_loss.sum() + neg_loss.sum()) / num_pos

def reg_l1_loss(pred, target, mask):
    mask = mask.expand_as(pred)
    return F.l1_loss(pred * mask, target * mask, reduction='sum') / (mask.sum() + 1e-4)

class KittiWithStem(KittiCenterNetDataset):
    def __getitem__(self, idx):
        sample      = super().__getitem__(idx)
        img_path    = self.image_files[idx]
        sample['img_stem'] = os.path.splitext(os.path.basename(img_path))[0]
        return sample

def train_one_config(cfg, train_dataset, val_dataset, label_dir, device,
                     num_epochs=None, val_interval=None,
                     early_stopping_patience=None, es_metric=None):
    num_epochs            = num_epochs            or NUM_EPOCHS
    val_interval          = val_interval          or VAL_INTERVAL
    early_stopping_patience = early_stopping_patience or EARLY_STOPPING_PATIENCE
    es_metric             = es_metric             or ES_METRIC

    train_loader = DataLoader(train_dataset, batch_size=cfg['batch_size'], shuffle=True, num_workers=NUM_WORKERS, pin_memory=True)
    val_loader = DataLoader(val_dataset, batch_size=cfg['batch_size'], shuffle=False, num_workers=NUM_WORKERS, pin_memory=True)

    model     = get_model(num_classes=NUM_CLASSES, device=device)
    optimizer = optim.Adam(model.parameters(), lr=cfg['lr'])
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=5)

    es_mode = 'min' if es_metric == 'val_loss' else 'max'
    es = EarlyStopping(patience=early_stopping_patience, metric_name=es_metric, mode=es_mode)

    history = {'train_loss': [], 'train_hm_loss': [], 'train_wh_loss': [], 'train_reg_loss': [], 'val_loss': [], 'val_map': [], 'val_miou': []}
    best_val_loss = float('inf')
    best_map      = 0.0

    for epoch in range(num_epochs):
        model.train()
        e_loss = e_hm = e_wh = e_reg = 0.0
        loop = tqdm(train_loader, desc=f'[{cfg["name"]}] Epoch {epoch+1}/{num_epochs} TRAIN', leave=True)

        for batch in loop:
            imgs     = batch['image'].to(device)
            gt_hm    = batch['hm'].to(device)
            gt_wh    = batch['wh'].to(device)
            gt_reg   = batch['reg'].to(device)
            gt_mask  = batch['reg_mask'].to(device)

            optimizer.zero_grad()
            out = model(imgs)

            hm_l  = focal_loss(out['hm'], gt_hm)
            wh_l  = cfg['wh_w']    * reg_l1_loss(out['wh'],  gt_wh,  gt_mask)
            reg_l = cfg['reg_w']   * reg_l1_loss(out['reg'], gt_reg, gt_mask)
            loss  = cfg['focal_w'] * hm_l + wh_l + reg_l

            loss.backward()
            optimizer.step()

            e_loss += loss.item(); e_hm += hm_l.item(); e_wh += wh_l.item(); e_reg += reg_l.item()

        n = len(train_loader)
        history['train_loss'].append(e_loss / n); history['train_hm_loss'].append(e_hm / n)
        history['train_wh_loss'].append(e_wh / n); history['train_reg_loss'].append(e_reg / n)

        if ((epoch + 1) % val_interval == 0 or epoch == num_epochs - 1):
            model.eval()
            val_loss_acc = 0.0
            with torch.no_grad():
                for batch in tqdm(val_loader, desc=f'  VAL Epoch {epoch+1}', leave=False):
                    imgs    = batch['image'].to(device)
                    gt_hm   = batch['hm'].to(device)
                    gt_wh   = batch['wh'].to(device)
                    gt_reg  = batch['reg'].to(device)
                    gt_mask = batch['reg_mask'].to(device)
                    out = model(imgs)
                    hm_l  = focal_loss(out['hm'], gt_hm)
                    wh_l  = cfg['wh_w'] * reg_l1_loss(out['wh'], gt_wh, gt_mask)
                    reg_l = cfg['reg_w'] * reg_l1_loss(out['reg'], gt_reg, gt_mask)
                    val_loss_acc += (cfg['focal_w'] * hm_l + wh_l + reg_l).item()

            avg_val_loss = val_loss_acc / len(val_loader)
            scheduler.step(avg_val_loss)

            full_metrics = evaluate_centernet_model(model, val_loader, label_dir, device, iou_thresh=0.5, score_thresh=0.3)
            avg_map, avg_miou = full_metrics['mAP'], full_metrics['mIoU']
            history['val_loss'].append(avg_val_loss); history['val_map'].append(avg_map); history['val_miou'].append(avg_miou)

            os.makedirs(CHECKPOINT_DIR, exist_ok=True)
            if avg_val_loss < best_val_loss:
                best_val_loss = avg_val_loss
                torch.save(model.state_dict(), os.path.join(CHECKPOINT_DIR, f'{cfg["name"]}_best_loss.pth'))
            if avg_map > best_map:
                best_map = avg_map
                torch.save(model.state_dict(), os.path.join(CHECKPOINT_DIR, f'{cfg["name"]}_best_map.pth'))

            es_val = {'val_loss': avg_val_loss, 'val_map': avg_map, 'val_miou': avg_miou}[es_metric]
            es.step(es_val, epoch, model)
            if es.should_stop: break

    es.restore_best_weights(model)
    torch.save(model.state_dict(), os.path.join(CHECKPOINT_DIR, f'{cfg["name"]}_best_weights.pth'))
    return model, history


def run_grid_search(data_dir=None, num_epochs=None, seed=42, val_interval=None, early_stopping_patience=None, es_metric=None):
    data_dir  = data_dir  or DATA_DIR
    label_dir = os.path.join(data_dir, 'label_2')
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    # ── [ĐÃ FIX] ĐỌC DATA TỪ GLOBAL SPLITS THAY VÌ TỰ CHIA ──
    splits_dir = os.path.join(_PROJECT_ROOT, "data", "kitti", "global_splits")
    if not os.path.exists(os.path.join(splits_dir, "train_ids.txt")):
        raise FileNotFoundError(f"[ERROR] Không tìm thấy file chia tập ở {splits_dir}. Vui lòng chạy file global_data_split.py trước!")

    with open(os.path.join(splits_dir, "train_ids.txt"), "r") as f:
        train_stems = [line.strip() for line in f.readlines() if line.strip()]
    with open(os.path.join(splits_dir, "val_ids.txt"), "r") as f:
        val_stems = [line.strip() for line in f.readlines() if line.strip()]

    train_files = [os.path.join(data_dir, 'image_2', f"{stem}.png") for stem in train_stems]
    val_files   = [os.path.join(data_dir, 'image_2', f"{stem}.png") for stem in val_stems]

    train_files = [f for f in train_files if os.path.exists(f)]
    val_files   = [f for f in val_files if os.path.exists(f)]

    base_train = KittiWithStem(root_dir=data_dir, split='train')
    base_train.image_files = train_files   

    base_val = KittiWithStem(root_dir=data_dir, split='train')
    base_val.image_files = val_files       

    print(f'[*] Split  : {len(train_files)} train | {len(val_files)} val')

    all_histories, all_models = [], []
    config_names = [c['name'] for c in GRID_CONFIGS]
    metric_results = {}

    for cfg in GRID_CONFIGS:
        model, history = train_one_config(
            cfg=cfg, train_dataset=base_train, val_dataset=base_val, label_dir=label_dir,
            device=device, num_epochs=num_epochs, val_interval=val_interval,
            early_stopping_patience=early_stopping_patience, es_metric=es_metric,
        )
        all_histories.append(history)
        all_models.append(model)

    final_val_loader = DataLoader(base_val, batch_size=4, shuffle=False, num_workers=NUM_WORKERS, pin_memory=True)

    for cfg, model in zip(GRID_CONFIGS, all_models):
        metrics = evaluate_centernet_model(model, final_val_loader, label_dir, device, iou_thresh=0.5, score_thresh=0.3)
        metric_results[cfg['name']] = metrics

    best_cfg = max(metric_results, key=lambda k: (metric_results[k]['mAP'] + metric_results[k]['mIoU']))
    
    best_idx   = config_names.index(best_cfg)
    torch.save(all_models[best_idx].state_dict(), os.path.join(CHECKPOINT_DIR, 'centernet_best_weights.pth'))

    ts          = datetime.now().strftime('%Y%m%d_%H%M%S')
    results_dir = os.path.join(CHECKPOINT_DIR, f'grid_search_{ts}')
    os.makedirs(results_dir, exist_ok=True)

    for cfg, hist in zip(GRID_CONFIGS, all_histories):
        with open(os.path.join(results_dir, f'{cfg["name"]}_history.json'), 'w') as f:
            json.dump(hist, f, indent=2)

    with open(os.path.join(results_dir, 'metric_results.json'), 'w') as f:
        json.dump(metric_results, f, indent=2)

    plot_dir = os.path.join(results_dir, 'plots')
    plot_all(all_histories, config_names, metric_results, plot_dir)

    return all_histories, metric_results

if __name__ == '__main__':
    run_grid_search(data_dir=DATA_DIR, num_epochs=NUM_EPOCHS, seed=42, val_interval=VAL_INTERVAL, early_stopping_patience=EARLY_STOPPING_PATIENCE, es_metric=ES_METRIC)