from dataclasses import dataclass
from pathlib import Path
import yaml

from src.detection.yolo.constants import PROJECT_ROOT


@dataclass
class UserKittiYoloConfig:
    use_dont_care_label: bool = False
    val_size: float = 0.2
    seed: int = 42

    n_epochs: int = 100
    patience: int = 10
    model_weights: str = "yolov8n.pt"
    device: str = "cuda"

    conf_thresh: float = 0.3
    iou_thresh: float = 0.5

    experiment_path: Path = PROJECT_ROOT / "experiments" / "detection"


def read_user_config() -> UserKittiYoloConfig:
    config_path = Path(__file__).parent / "config.yaml"

    with open(config_path, "r", encoding="utf-8") as f:
        raw = yaml.safe_load(f) or {}

    if "experiment_path" in raw:
        raw["experiment_path"] = (PROJECT_ROOT / raw["experiment_path"]).resolve()

    valid_keys = set(UserKittiYoloConfig.__dataclass_fields__.keys())
    filtered = {k: v for k, v in raw.items() if k in valid_keys}

    return UserKittiYoloConfig(**filtered)
