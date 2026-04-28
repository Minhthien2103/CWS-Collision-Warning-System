import os
from pathlib import Path

SELECTED_CLASSES = [
    "DontCare",     
    "Car",          
    "Van",          
    "Truck",        
    "Pedestrian",   
    "Cyclist"       
]

KITTI_CLASSNAME_TO_NUMBER = {classname: i for i, classname in enumerate(SELECTED_CLASSES)}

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

KEY_DONT_CARE = "DontCare"

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent.parent

KITTI_ROOT = PROJECT_ROOT / "data" / "kitti"

KITTI_DETECTION_TRAIN_PATH = str(KITTI_ROOT / "training")

KITTI_DEFAULT_SIZE = (1242, 375)
YOLO_DEFAULT_SIZE = (640, 640)