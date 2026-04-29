import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.append(str(PROJECT_ROOT))

from ultralytics import YOLO
from src.detection.yolo.utils import UserKittiYoloConfig, read_user_config

YAML_PATH = PROJECT_ROOT / "data" / "kitti" / "processed_yolo" / "kitti.yaml"


def get_model(user_config: UserKittiYoloConfig) -> YOLO:
    return YOLO("yolov8n.pt")


def train_baseline(user_config: UserKittiYoloConfig):
    model = get_model(user_config=user_config)
    model.train(
        data=str(YAML_PATH),
        epochs=user_config.n_epochs,
        patience=user_config.patience,
        imgsz=640,
        batch=16,
        project=str((user_config.experiment_path / "yolo_baseline").resolve()),
        name="train_result",
        exist_ok=True,
        device=user_config.device,
    )


def train_high_res(user_config: UserKittiYoloConfig):
    model = get_model(user_config=user_config)
    model.train(
        data=str(YAML_PATH),
        epochs=user_config.n_epochs,
        patience=user_config.patience,
        imgsz=1280,
        batch=8,
        project=str((user_config.experiment_path / "yolo_high_res").resolve()),
        name="train_result",
        device=user_config.device,
    )


def train_hardcore(user_config: UserKittiYoloConfig):
    model = get_model(user_config=user_config)
    model.train(
        data=str(YAML_PATH),
        epochs=user_config.n_epochs,
        patience=user_config.patience,
        imgsz=640,
        batch=16,
        degrees=0.0,
        translate=0.0,
        scale=0.0,
        hsv_h=0.1,
        hsv_s=0.8,
        hsv_v=0.8,
        project=str((user_config.experiment_path / "yolo_hardcore").resolve()),
        name="train_result",
        device=user_config.device,
    )


def main():
    user_config = read_user_config()
    
    # train_baseline(user_config)
    
    train_high_res(user_config)
    
    # train_hardcore(user_config)

if __name__ == "__main__":
    main()