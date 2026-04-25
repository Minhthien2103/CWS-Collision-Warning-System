"""
CenterNet model for object detection
5 Classes: Car, Van, Truck, Pedestrian, Cyclist
"""
from detectors.centernet_detector import CenterNetResNet18
from .model import get_model
from .dataset import KittiCenterNetDataset

__all__ = ['CenterNetResNet18', 'get_model', 'KittiCenterNetDataset']
