from pathlib import Path

PROJECT_ROOT   = Path(__file__).resolve().parent.parent.parent.parent
CHECKPOINT_DIR = str(PROJECT_ROOT / "checkpoints" / "ssd")
LOG_DIR        = str(PROJECT_ROOT / "logs")
DATA_DIR       = str(PROJECT_ROOT / "data" / "kitti")

# ── Dataset ────────────────────────────────────────────────────
CLASSES = [
    "Background",   # 0
    "Car",          # 1
    "Van",          # 2
    "Truck",        # 3
    "Pedestrian",   # 4
    "Cyclist",      # 5
]
NUM_CLASSES = len(CLASSES)  # 6

# ── Model ──────────────────────────────────────────────────────
INPUT_SIZE     = 300
ANCHOR_SIZES   = [30, 60, 111, 162, 213, 264]
ANCHOR_SIZES_2 = [60, 111, 162, 213, 264, 315]
FEATURE_MAPS   = [37, 18, 9, 5, 3, 1]
ASPECT_RATIOS  = [[2], [2, 3], [2, 3], [2, 3], [2], [2]]
NUM_ANCHORS    = [4, 6, 6, 6, 4, 4]

# ── Training ───────────────────────────────────────────────────
BATCH_SIZE    = 8
EPOCHS        = 100
LR            = 1e-3
MOMENTUM      = 0.9
WEIGHT_DECAY  = 5e-4
LR_MILESTONES = [70, 90]
LR_GAMMA      = 0.1
WARMUP_EPOCHS = 2
GRAD_CLIP     = 1.0
TRAIN_SPLIT   = 0.8
NUM_WORKERS   = 2

# ── Loss ───────────────────────────────────────────────────────
NEG_POS_RATIO = 3
IOU_THRESHOLD = 0.5
