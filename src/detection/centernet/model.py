"""
CenterNet model getter function
Follows FRCNN pattern: detector contains architecture, model.py provides get_model()
"""
from src.detection.centernet.detector import CenterNetResNet18
from src.detection.centernet.config import NUM_CLASSES


def get_model(num_classes=NUM_CLASSES, device=None):
    """
    Get CenterNet model
    
    Args:
        num_classes: Number of object classes (default: NUM_CLASSES from config)
        device: Device to move model to (optional)
        
    Returns:
        CenterNetResNet18 model instance
    """
    model = CenterNetResNet18(num_classes=num_classes)
    if device:
        model.to(device)
    return model
