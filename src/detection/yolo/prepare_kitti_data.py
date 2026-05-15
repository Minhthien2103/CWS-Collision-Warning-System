import sys
from pathlib import Path
import csv
import json
import os
import shutil
from dataclasses import dataclass
from typing import List, Tuple

from PIL import Image
from tqdm import tqdm
import yaml

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.append(str(PROJECT_ROOT))

from src.detection.yolo.constants import (
    KEY_DONT_CARE,
    KITTI_COLUMNS,
    KITTI_DETECTION_TRAIN_PATH,
    YOLO_TRAIN_CLASS_NAMES,
    YOLO_TRAIN_CLASSNAME_TO_ID,
    KITTI_TO_DEMO_CLASS_ID,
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
    processed_yolo_splits_path: Path
    processed_yolo_config_file_path: Path


def get_kitti_train_config(path: os.PathLike = KITTI_DETECTION_TRAIN_PATH) -> KittiTrainConfig:
    dir_path = Path(path)
    processed_kitti_dir_path = dir_path.parent / "processed_kitti"
    processed_yolo_dir_path = dir_path.parent / "processed_yolo"

    return KittiTrainConfig(
        dir_path=dir_path,
        processed_kitti_dir_path=processed_kitti_dir_path,
        processed_yolo_dir_path=processed_yolo_dir_path,
        raw_imgs_path=dir_path / "image_2",
        raw_labels_path=dir_path / "label_2",
        raw_calib_path=dir_path / "calib",
        processed_kitti_labels_path=processed_kitti_dir_path / "labels_all",
        processed_kitti_classes_file_path=processed_kitti_dir_path / "classes.json",
        processed_yolo_train_path=processed_yolo_dir_path / "train",
        processed_yolo_valid_path=processed_yolo_dir_path / "valid",
        processed_yolo_splits_path=processed_yolo_dir_path / "splits",
        processed_yolo_config_file_path=processed_yolo_dir_path / "kitti.yaml",
    )


def convert_bbox_to_yolo_format(
    bbox: Tuple[float, float, float, float],
    size: Tuple[int, int],
) -> Tuple[float, float, float, float]:
    """bbox=(xmin, xmax, ymin, ymax), size=(width, height)."""
    img_w, img_h = size
    x_center = ((bbox[0] + bbox[1]) / 2.0) / img_w
    y_center = ((bbox[2] + bbox[3]) / 2.0) / img_h
    box_w = (bbox[1] - bbox[0]) / img_w
    box_h = (bbox[3] - bbox[2]) / img_h

    # Clamp to valid YOLO range
    x_center = min(max(x_center, 0.0), 1.0)
    y_center = min(max(y_center, 0.0), 1.0)
    box_w = min(max(box_w, 0.0), 1.0)
    box_h = min(max(box_h, 0.0), 1.0)
    return x_center, y_center, box_w, box_h


def _reset_dir(path: Path) -> None:
    if path.exists():
        shutil.rmtree(path)
    path.mkdir(parents=True, exist_ok=True)


def preprocess_kitti_data(kitti_config: KittiTrainConfig, user_config: UserKittiYoloConfig):
    def get_sample_id(path: Path) -> str:
        return path.stem

    def parse_sample(sample_labels_path: Path, sample_image_path: Path) -> List[Tuple]:
        labels = []
        size = Image.open(sample_image_path).size

        with open(sample_labels_path, encoding="utf-8") as csv_file:
            reader = csv.DictReader(csv_file, fieldnames=KITTI_COLUMNS, delimiter=" ")
            for row in reader:
                cls_name = row["label"]

                if cls_name == KEY_DONT_CARE:
                    continue
                if cls_name not in YOLO_TRAIN_CLASSNAME_TO_ID:
                    continue

                try:
                    bbox = (
                        float(row["bbox_xmin"]),
                        float(row["bbox_xmax"]),
                        float(row["bbox_ymin"]),
                        float(row["bbox_ymax"]),
                    )
                    distance = float(row["distance"])
                except (TypeError, ValueError):
                    continue

                yolo_cls = YOLO_TRAIN_CLASSNAME_TO_ID[cls_name]
                demo_cls = KITTI_TO_DEMO_CLASS_ID[cls_name]
                yolo_bbox = convert_bbox_to_yolo_format(bbox=bbox, size=size)
                labels.append((yolo_cls,) + yolo_bbox + (distance, demo_cls))

        return labels

    kitti_config.processed_kitti_dir_path.mkdir(parents=True, exist_ok=True)
    _reset_dir(kitti_config.processed_kitti_labels_path)

    all_images = sorted(kitti_config.raw_imgs_path.glob("*.png"))
    if not all_images:
        raise FileNotFoundError(f"No PNG images found in {kitti_config.raw_imgs_path}")

    for img_path in tqdm(all_images, desc="Generating intermediate KITTI→YOLO labels"):
        sample_id = get_sample_id(img_path)
        lbl_path = kitti_config.raw_labels_path / f"{sample_id}.txt"
        if not lbl_path.exists():
            continue

        labels = parse_sample(sample_labels_path=lbl_path, sample_image_path=img_path)

        with open(kitti_config.processed_kitti_labels_path / f"{sample_id}.txt", "w", encoding="utf-8") as f:
            for lbl in labels:
                f.write("{} {:.8f} {:.8f} {:.8f} {:.8f} {:.6f} {}\n".format(*lbl))

    with open(kitti_config.processed_kitti_classes_file_path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "yolo_train_class_names": YOLO_TRAIN_CLASS_NAMES,
                "yolo_train_classname_to_id": YOLO_TRAIN_CLASSNAME_TO_ID,
                "demo_class_mapping": KITTI_TO_DEMO_CLASS_ID,
            },
            f,
            indent=2,
        )

    print("[1/4] KITTI labels preprocessed for YOLO 5-class training")


def prepare_yolo_data(kitti_config: KittiTrainConfig, user_config: UserKittiYoloConfig):
    def remove_extra_columns(src_label_path: Path, dst_label_path: Path):
        with open(src_label_path, "r", encoding="utf-8") as f:
            lines = f.readlines()

        with open(dst_label_path, "w", encoding="utf-8") as f:
            for line in lines:
                parts = line.split()
                if len(parts) >= 5:
                    f.write(" ".join(parts[:5]) + "\n")

    all_images = sorted(kitti_config.raw_imgs_path.glob("*.png"))
    all_pairs = []
    for img_path in all_images:
        label_path = kitti_config.processed_kitti_labels_path / f"{img_path.stem}.txt"
        if label_path.exists():
            all_pairs.append((img_path, label_path))

    if not all_pairs:
        raise RuntimeError("No image/label pairs found. Run preprocess_kitti_data first.")

    # ── [ĐÃ FIX] ĐỌC DATA TỪ GLOBAL SPLITS THAY VÌ TỰ CHIA ──
    global_splits_dir = PROJECT_ROOT / "data" / "kitti" / "global_splits"
    if not global_splits_dir.exists():
        raise FileNotFoundError(f"Chưa chạy file global_data_split.py! Không tìm thấy: {global_splits_dir}")

    with open(global_splits_dir / "train_ids.txt", "r") as f:
        train_stems = set([line.strip() for line in f.readlines()])
    with open(global_splits_dir / "val_ids.txt", "r") as f:
        val_stems = set([line.strip() for line in f.readlines()])

    train_set = [pair for pair in all_pairs if pair[0].stem in train_stems]
    valid_set = [pair for pair in all_pairs if pair[0].stem in val_stems]

    _reset_dir(kitti_config.processed_yolo_train_path)
    _reset_dir(kitti_config.processed_yolo_valid_path)
    kitti_config.processed_yolo_splits_path.mkdir(parents=True, exist_ok=True)

    for dir_path in [kitti_config.processed_yolo_train_path, kitti_config.processed_yolo_valid_path]:
        (dir_path / "images").mkdir(parents=True, exist_ok=True)
        (dir_path / "labels").mkdir(parents=True, exist_ok=True)

    def copy_dataset(dataset, target_dir: Path, desc: str):
        ids = []
        for image_path, label_path in tqdm(dataset, desc=desc):
            ids.append(image_path.stem)
            shutil.copy2(image_path, target_dir / "images" / image_path.name)
            remove_extra_columns(label_path, target_dir / "labels" / label_path.name)
        return ids

    train_ids = copy_dataset(train_set, kitti_config.processed_yolo_train_path, "Preparing YOLO train data")
    print("[2/4] YOLO training data processed")

    valid_ids = copy_dataset(valid_set, kitti_config.processed_yolo_valid_path, "Preparing YOLO validation data")
    print("[3/4] YOLO validation data processed")

    # Lưu lại bản copy của splits vào thư mục YOLO cho tương thích (nếu cần)
    (kitti_config.processed_yolo_splits_path / "train_ids.txt").write_text("\n".join(train_ids), encoding="utf-8")
    (kitti_config.processed_yolo_splits_path / "val_ids.txt").write_text("\n".join(valid_ids), encoding="utf-8")

    create_yolo_yaml_file(kitti_config=kitti_config)
    print("[4/4] YOLO config file processed")


def create_yolo_yaml_file(kitti_config: KittiTrainConfig):
    yaml_content = {
        "path": str(kitti_config.processed_yolo_dir_path.resolve().as_posix()),
        "train": "train/images",
        "val": "valid/images",
        "nc": len(YOLO_TRAIN_CLASS_NAMES),
        "names": {i: name for i, name in enumerate(YOLO_TRAIN_CLASS_NAMES)},
    }

    with open(kitti_config.processed_yolo_config_file_path, "w", encoding="utf-8") as f:
        yaml.dump(yaml_content, f, default_flow_style=False, sort_keys=False)


def main():
    kitti_config = get_kitti_train_config(path=KITTI_DETECTION_TRAIN_PATH)
    user_config = read_user_config()

    preprocess_kitti_data(kitti_config=kitti_config, user_config=user_config)
    prepare_yolo_data(kitti_config=kitti_config, user_config=user_config)


if __name__ == "__main__":
    main()