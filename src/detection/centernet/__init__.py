"""
CenterNet model for object detection
5 Classes: Car, Van, Truck, Pedestrian, Cyclist
"""
from src.detection.centernet.detector import CenterNetResNet18
from src.detection.centernet.model import get_model
from src.detection.centernet.dataset_preprocess import KittiCenterNetDataset

__all__ = ['CenterNetResNet18', 'get_model', 'KittiCenterNetDataset']
