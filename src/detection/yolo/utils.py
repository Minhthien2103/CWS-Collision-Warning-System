from dataclasses import dataclass
from pathlib import Path
import yaml

from src.detection.yolo.constants import PROJECT_ROOT

@dataclass
class UserKittiYoloConfig:
    use_dont_care_label: bool
    val_size: float
    n_epochs: int
    patience: int
    experiment_path: Path
    device: str

def read_user_config() -> UserKittiYoloConfig:
    config_path = Path(__file__).parent / "config.yaml"
    
    with open(config_path, "r") as f:
        user_config = yaml.safe_load(f)
        
    relative_exp_path = user_config["experiment_path"]
    user_config["experiment_path"] = (PROJECT_ROOT / relative_exp_path).resolve()
    
    return UserKittiYoloConfig(**user_config)