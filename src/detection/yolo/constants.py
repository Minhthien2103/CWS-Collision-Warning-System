from pathlib import Path

# =========================
# Class mapping conventions
# =========================
# YOLO internal training IDs:
#   0=Car, 1=Van, 2=Truck, 3=Pedestrian, 4=Cyclist
#
# Common demo output IDs:
#   1=Car, 2=Van, 3=Truck, 4=Pedestrian, 5=Cyclist

YOLO_TRAIN_CLASS_NAMES = [
    "Car",
    "Van",
    "Truck",
    "Pedestrian",
    "Cyclist",
]

YOLO_TRAIN_CLASSNAME_TO_ID = {
    name: idx for idx, name in enumerate(YOLO_TRAIN_CLASS_NAMES)
}

YOLO_ID_TO_DEMO_ID = {
    0: 1,
    1: 2,
    2: 3,
    3: 4,
    4: 5,
}

DEMO_ID_TO_YOLO_ID = {
    demo_id: yolo_id for yolo_id, demo_id in YOLO_ID_TO_DEMO_ID.items()
}

DEMO_CLASS_NAMES = {
    1: "Car",
    2: "Van",
    3: "Truck",
    4: "Pedestrian",
    5: "Cyclist",
}

KITTI_TO_DEMO_CLASS_ID = {
    "Car": 1,
    "Van": 2,
    "Truck": 3,
    "Pedestrian": 4,
    "Cyclist": 5,
}

KEY_DONT_CARE = "DontCare"

KITTI_COLUMNS = [
    "label",
    "truncated",
    "occluded",
    "alpha",
    "bbox_xmin",
    "bbox_ymin",
    "bbox_xmax",
    "bbox_ymax",
    "3d_h",
    "3d_w",
    "3d_l",
    "3d_x",
    "3d_y",
    "distance",
    "rot",
]

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent.parent

KITTI_ROOT = PROJECT_ROOT / "data" / "kitti"
KITTI_DETECTION_TRAIN_PATH = str(KITTI_ROOT / "training")

CHECKPOINT_DIR = PROJECT_ROOT / "checkpoints" / "yolo"

# Canonical YOLO checkpoint used by demo/evaluation.
# This should contain the best checkpoint from Config_B_HighResolution.
DEFAULT_YOLO_BEST_PATH = CHECKPOINT_DIR / "bestv2.pt"

KITTI_DEFAULT_SIZE = (1242, 375)
YOLO_DEFAULT_SIZE = (640, 640)
YOLO_BEST_IMGSZ = 960