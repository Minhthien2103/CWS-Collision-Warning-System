"""
Configuration for CenterNet training
"""
import os
os.environ['KMP_DUPLICATE_LIB_OK'] = 'True'

# Get the base directory (Collision-Warning-System root)
BASE_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

# Data directories
DATA_DIR = os.path.join(BASE_DIR, "data", "kitti", "training")
KITTI_OBJ_DIR = os.path.join(BASE_DIR, "data", "kitti_object", "training")

IMAGE_DIR = os.path.join(DATA_DIR, "image_2")
LABEL_DIR = os.path.join(DATA_DIR, "label_2")
CALIB_DIR = os.path.join(DATA_DIR, "calib")

# Checkpoint directory (centernet sub-folder)
CHECKPOINT_DIR = os.path.join(BASE_DIR, "checkpoints", "centernet")

# Model hyperparameters
NUM_CLASSES = 5  # Car, Van, Truck, Pedestrian, Cyclist

# Training parameters
BATCH_SIZE = 4
LEARNING_RATE = 1.25e-4
NUM_EPOCHS = 50
NUM_WORKERS = 2

# Validation parameters
VAL_INTERVAL = 2
EARLY_STOPPING_PATIENCE = 10
ES_METRIC = 'val_loss'  # Options: 'val_loss', 'val_map', 'val_miou'

# Input/Output sizes
INPUT_SIZE = (512, 512)
DOWNSAMPLE_RATIO = 4
OUTPUT_SIZE = (INPUT_SIZE[0] // DOWNSAMPLE_RATIO, INPUT_SIZE[1] // DOWNSAMPLE_RATIO)

# Class mappings
CLASS_NAMES = {
    0: 'Car',
    1: 'Van',
    2: 'Truck',
    3: 'Pedestrian',
    4: 'Cyclist',
}

CLASS_IDS = {v: k for k, v in CLASS_NAMES.items()}

# Normalization parameters
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]

# Loss function weights
FOCAL_LOSS_WEIGHT = 1.0
WH_LOSS_WEIGHT = 0.1
REG_LOSS_WEIGHT = 1.0

# Per-class focal loss weights (Car, Van, Truck, Pedestrian, Cyclist)
# Lower weight for Car (dominant class), higher for rare classes
CLASS_WEIGHTS = [0.35, 1.05, 1.45, 0.90, 1.25]