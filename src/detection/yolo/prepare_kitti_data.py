import sys
from pathlib import Path

import csv
import json
import os
import shutil
from dataclasses import dataclass
from typing import List, Tuple

from PIL import Image
from sklearn.model_selection import train_test_split
from tqdm import tqdm
import yaml

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.append(str(PROJECT_ROOT))

from src.detection.yolo.constants import (
    KEY_DONT_CARE, 
    KITTI_CLASSNAME_TO_NUMBER, 
    KITTI_COLUMNS, 
    KITTI_DETECTION_TRAIN_PATH,
    SELECTED_CLASSES
)
from src.detection.yolo.utils import UserKittiYoloConfig, read_user_config


@dataclass
class KittiTrainConfig:
    dir_path: Path
    processed_kitti_dir_path: Path
    processed_yolo_dir_path: Path
    raw_imgs_path: Path
    raw_labels_path: Path
    raw_calib_path: Path
    processed_kitti_labels_path: Path
    processed_kitti_classes_file_path: Path
    processed_yolo_train_path: Path
    processed_yolo_valid_path: Path
    processed_yolo_config_file_path: Path


def get_kitti_train_config(path: os.PathLike = KITTI_DETECTION_TRAIN_PATH) -> KittiTrainConfig:
    dir_path = Path(path)
    processed_kitti_dir_path = dir_path.parent / "processed_kitti"
    processed_yolo_dir_path = dir_path.parent / "processed_yolo"

    config = {
        "dir_path": dir_path,
        "processed_kitti_dir_path": processed_kitti_dir_path,
        "processed_yolo_dir_path": processed_yolo_dir_path,
        "raw_imgs_path": dir_path / "image_2",    
        "raw_labels_path": dir_path / "label_2",  
        "raw_calib_path": dir_path / "calib",
        "processed_kitti_labels_path": processed_kitti_dir_path / "labels_all",
        "processed_kitti_classes_file_path": processed_kitti_dir_path / "classes.json",
        "processed_yolo_train_path": processed_yolo_dir_path / "train",
        "processed_yolo_valid_path": processed_yolo_dir_path / "valid",
        "processed_yolo_config_file_path": processed_yolo_dir_path / "kitti.yaml",
    }
    return KittiTrainConfig(**config)


def convert_bbox_to_yolo_format(bbox: Tuple[float, float, float, float], size: Tuple[int, int]) -> Tuple[float, float, float, float]:
    dw, dh = 1.0 / size[0], 1.0 / size[1]
    x = (bbox[0] + bbox[1]) / 2.0
    y = (bbox[2] + bbox[3]) / 2.0
    w = bbox[1] - bbox[0]
    h = bbox[3] - bbox[2]
    return (x * dw, y * dh, w * dw, h * dh)


def preprocess_kitti_data(kitti_config: KittiTrainConfig, user_config: UserKittiYoloConfig):
    def get_sample_id(path: Path) -> str:
        return os.path.splitext(os.path.basename(path))[0]

    def get_sample_class_number(sample_class: str) -> int | None:
        if sample_class in KITTI_CLASSNAME_TO_NUMBER:
            return KITTI_CLASSNAME_TO_NUMBER[sample_class]
        return None

    def parse_sample(sample_labels_path: Path, sample_image_path: Path) -> List[Tuple]:
        yolo_labels = []
        with open(sample_labels_path) as csv_file:
            reader = csv.DictReader(csv_file, fieldnames=KITTI_COLUMNS, delimiter=" ")
            for row in reader:
                class_number = get_sample_class_number(sample_class=row["label"])
                if class_number is not None:
                    size = Image.open(sample_image_path).size
                    bbox = (
                        float(row["bbox_xmin"]),
                        float(row["bbox_xmax"]),
                        float(row["bbox_ymin"]),
                        float(row["bbox_ymax"]),
                    )
                    dist = float(row["distance"])
                    yolo_bbox = convert_bbox_to_yolo_format(bbox=bbox, size=size)
                    yolo_labels.append((class_number,) + yolo_bbox + (dist,))
        return yolo_labels

    os.makedirs(kitti_config.processed_kitti_labels_path, exist_ok=True)

    all_images = sorted(list(kitti_config.raw_imgs_path.glob("*.png")))
    all_labels = sorted(list(kitti_config.raw_labels_path.glob("*.txt")))

    for img_path, lbl_path in tqdm(zip(all_images, all_labels), desc="Generating labels...", total=len(all_images)):
        sample_id = get_sample_id(path=lbl_path)
        yolo_labels = parse_sample(sample_labels_path=lbl_path, sample_image_path=img_path)

        with open(os.path.join(kitti_config.processed_kitti_labels_path, f"{sample_id}.txt"), "w") as f:
            for lbl in yolo_labels:
                f.write("{} {} {} {} {} {}\n".format(*lbl))

    with open(kitti_config.processed_kitti_classes_file_path, "w") as f:
        json.dump(obj=KITTI_CLASSNAME_TO_NUMBER, fp=f)
    print("[1/4] Kitti data preprocessed (Filtered to 5 classes)")


def prepare_yolo_data(kitti_config: KittiTrainConfig, user_config: UserKittiYoloConfig):
    def remove_distance_label(label_path):
        with open(label_path, "r") as f:
            lines = f.readlines()
        with open(label_path, "w") as f:
            for line in lines:
                f.write(" ".join(line.split()[:-1]) + "\n")

    all_images = sorted(list(kitti_config.raw_imgs_path.glob("*.png")))
    all_labels = sorted(list(kitti_config.processed_kitti_labels_path.glob("*.txt")))

    all_pairs = list(zip(all_images, all_labels))

    train_set, valid_set = train_test_split(all_pairs, test_size=user_config.val_size, shuffle=True)

    for dir_path in [kitti_config.processed_yolo_train_path, kitti_config.processed_yolo_valid_path]:
        os.makedirs(dir_path / "images", exist_ok=True)
        os.makedirs(dir_path / "labels", exist_ok=True)

    def copy_and_clean_data(dataset, target_dir, desc):
        for image_path, label_path in tqdm(dataset, desc=desc):
            target_image_path = target_dir / "images" / image_path.name
            target_label_path = target_dir / "labels" / label_path.name
            shutil.copy(image_path, target_image_path)
            shutil.copy(label_path, target_label_path)
            remove_distance_label(target_label_path)

    copy_and_clean_data(train_set, kitti_config.processed_yolo_train_path, "Preparing YOLO train data")
    print("[2/4] YOLO training data processed")

    copy_and_clean_data(valid_set, kitti_config.processed_yolo_valid_path, "Preparing YOLO valid data")
    print("[3/4] YOLO validation data processed")

    create_yolo_yaml_file(kitti_config=kitti_config)
    print("[4/4] YOLO config file processed")


def create_yolo_yaml_file(kitti_config: KittiTrainConfig):
    yaml_content = {
        "path": str(kitti_config.processed_yolo_dir_path.resolve().as_posix()), 
        "names": {i: name for i, name in enumerate(SELECTED_CLASSES)},
        "nc": len(SELECTED_CLASSES),
        "train": "train/images",
        "val": "valid/images",
    }
    with open(kitti_config.processed_yolo_config_file_path, "w") as f:
        yaml.dump(yaml_content, f, default_flow_style=False, sort_keys=False)


def main():
    kitti_config = get_kitti_train_config(path=KITTI_DETECTION_TRAIN_PATH)
    user_config = read_user_config()

    preprocess_kitti_data(kitti_config=kitti_config, user_config=user_config)
    prepare_yolo_data(kitti_config=kitti_config, user_config=user_config)


if __name__ == "__main__":
    main()