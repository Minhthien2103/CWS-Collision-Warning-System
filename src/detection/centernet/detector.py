"""
CenterNet detector for object detection
Detects 5 classes: Car, Van, Truck, Pedestrian, Cyclist
"""
import os
os.environ['KMP_DUPLICATE_LIB_OK'] = 'True'

import glob
import torch
import torch.nn as nn
import torchvision.models as models
import torch.nn.functional as F
from torchvision import transforms as T
import numpy as np

from src.detection.base_detector import BaseDetector
from src.config import CENTERNET_CHECKPOINT_PATH, NUM_CLASSES, SCORE_THRESH


class CenterNetResNet18(nn.Module):
    """
    CenterNet model using ResNet-18 as backbone
    
    Architecture:
    - Backbone: ResNet-18 (extracts features, downsamples 32x)
    - Neck: 3 deconvolution layers (upsamples back to 4x downsampling)
    - Heads: 3 prediction branches for heatmap, size, and offset
    
    Output:
    - heatmap (hm): [B, num_classes, H/4, W/4] - confidence maps for each class
    - size (wh): [B, 2, H/4, W/4] - predicted width and height
    - offset (reg): [B, 2, H/4, W/4] - sub-pixel center offsets
    """
    
    def __init__(self, num_classes=5):
        super(CenterNetResNet18, self).__init__()
        
        # 1. BACKBONE: Pretrained ResNet-18
        # Output shape: (B, 512, H/32, W/32)
        resnet = models.resnet18(pretrained=True)
        
        self.backbone = nn.Sequential(
            resnet.conv1,
            resnet.bn1,
            resnet.relu,
            resnet.maxpool,
            resnet.layer1,   # Downsamples 4x
            resnet.layer2,   # Downsamples 8x
            resnet.layer3,   # Downsamples 16x
            resnet.layer4    # Downsamples 32x
        )
        
        # 2. NECK: Upsampling (Deconvolution layers)
        # Input: (B, 512, H/32, W/32)
        # Output: (B, 64, H/4, W/4)
        self.neck = nn.Sequential(
            # Upsample 1: 512 -> 256 channels (32x -> 16x)
            nn.ConvTranspose2d(512, 256, kernel_size=4, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            
            # Upsample 2: 256 -> 128 channels (16x -> 8x)
            nn.ConvTranspose2d(256, 128, kernel_size=4, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            
            # Upsample 3: 128 -> 64 channels (8x -> 4x)
            nn.ConvTranspose2d(128, 64, kernel_size=4, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True)
        )
        
        # 3. HEADS: 3 Independent Prediction Branches
        
        # Head 1: Heatmap (center probability maps for each class)
        # Output: [B, num_classes, H/4, W/4]
        self.head_hm = nn.Sequential(
            nn.Conv2d(64, 64, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, num_classes, kernel_size=1)
        )
        
        # Head 2: Width & Height (bounding box size)
        # Output: [B, 2, H/4, W/4]
        self.head_wh = nn.Sequential(
            nn.Conv2d(64, 64, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 2, kernel_size=1)
        )
        
        # Head 3: Local Offset (sub-pixel refinement)
        # Output: [B, 2, H/4, W/4]
        self.head_reg = nn.Sequential(
            nn.Conv2d(64, 64, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 2, kernel_size=1)
        )

    def forward(self, x):
        """
        Forward pass
        
        Args:
            x: Input tensor [B, 3, 512, 512]
            
        Returns:
            Dictionary containing:
            - 'hm': Heatmap [B, num_classes, 128, 128]
            - 'wh': Width & Height [B, 2, 128, 128]
            - 'reg': Offset [B, 2, 128, 128]
        """
        # Extract features with backbone
        features = self.backbone(x)
        
        # Upsample features with neck
        upsampled_features = self.neck(features)
        
        # Generate predictions from 3 heads
        hm = self.head_hm(upsampled_features)
        hm = torch.sigmoid(hm)  # Apply sigmoid to constrain to [0, 1]
        
        wh = self.head_wh(upsampled_features)
        reg = self.head_reg(upsampled_features)
        
        return {
            'hm': hm,
            'wh': wh,
            'reg': reg
        }


class CenterNetDetector(BaseDetector):
    """
    CenterNet-based detector inheriting from BaseDetector
    Detects 5 classes: Car, Van, Truck, Pedestrian, Cyclist
    """
    
    def __init__(self, model_path=None):
        """
        Initialize CenterNet detector
        
        Args:
            model_path: Path to checkpoint file. If None, finds latest checkpoint.
        """
        self.model_path = model_path or self._find_checkpoint()
        if not self.model_path:
            raise FileNotFoundError(
                "No checkpoint found. Train the model first or pass model_path explicitly."
            )

        self.num_classes = NUM_CLASSES
        self.confidence_threshold = SCORE_THRESH
        self.device = 'cuda' if torch.cuda.is_available() else 'cpu'
        
        # Input size for CenterNet
        self.input_size = (512, 512)
        self.heatmap_size = (128, 128)
        self.scale_ratio = self.input_size[0] / self.heatmap_size[0]  # 4.0
        
        # Preprocessing transform
        self.transform = T.Compose([
            T.ToTensor(),
            T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])
        
        self.load_model()

    def _find_checkpoint(self):
        """
        Find latest checkpoint in checkpoints/centernet/ directory

        Returns:
            Path to checkpoint file or None if not found
        """
        checkpoint_dir = CENTERNET_CHECKPOINT_PATH
        if not os.path.exists(checkpoint_dir):
            return None

        # Try best model first
        best_path = os.path.join(checkpoint_dir, 'centernet_best_weights.pth')
        if os.path.exists(best_path):
            return best_path

        # Otherwise find latest centernet checkpoint
        files = glob.glob(os.path.join(checkpoint_dir, 'centernet*.pth'))
        return max(files, key=os.path.getmtime) if files else None

    def load_model(self):
        """
        Build CenterNet architecture and load checkpoint weights
        """
        # Build architecture
        model = CenterNetResNet18(num_classes=self.num_classes)

        # Load checkpoint weights
        checkpoint = torch.load(self.model_path, map_location=self.device)
        
        # Support full checkpoint dict and raw state_dict
        if isinstance(checkpoint, dict) and 'model_state_dict' in checkpoint:
            state_dict = checkpoint['model_state_dict']
        else:
            state_dict = checkpoint
        
        model.load_state_dict(state_dict)
        print(f"[CenterNet] Loaded weights from: {self.model_path}")

        model.to(self.device)
        model.eval()
        self.model = model

    def preprocess(self, image):
        """
        Convert a PIL Image to a normalized Tensor and move to device
        
        Args:
            image: PIL Image (RGB)
            
        Returns:
            torch.Tensor of shape [C, H, W] on self.device
        """
        # Resize to input size
        image = image.resize(self.input_size)
        tensor = self.transform(image)
        return tensor.to(self.device)

    def inference(self, preprocessed_input):
        """
        Run the CenterNet model forward pass.

        Args:
            preprocessed_input: torch.Tensor [C, H, W] on self.device

        Returns:
            dict with keys 'hm', 'wh', 'reg'
        """
        with torch.no_grad():
            return self.model(preprocessed_input.unsqueeze(0))

    def decode_centernet(self, hm, wh, reg, threshold=0.15, keep_top_k=200):
        """
        Decode CenterNet outputs into bounding boxes
        
        Args:
            hm: Heatmap [B, num_classes, H, W]
            wh: Width/Height [B, 2, H, W]
            reg: Offset [B, 2, H, W]
            threshold: Confidence threshold
            keep_top_k: Maximum number of detections to keep per image
            
        Returns:
            Tuple of (boxes, scores, class_ids)
        """
        batch, cat, height, width = hm.size()

        # Apply soft local maxima suppression
        hm_pad = F.pad(hm, (1, 1, 1, 1), mode='constant', value=-1)
        hm_max = F.max_pool2d(hm_pad, kernel_size=3, stride=1, padding=0)
        keep = (hm_max <= hm).float()
        hm_filtered = hm * keep

        # Get top K detections
        hm_flat = hm_filtered.view(batch, -1)
        scores, inds = torch.topk(hm_flat, min(keep_top_k, hm_flat.shape[1]), dim=1)

        # Decode indices to (class, row, col)
        class_ids = inds // (height * width)
        inds = inds % (height * width)

        ys = (inds.float() / width).float()
        xs = (inds.float() % width).float()

        # Gather offset and size at detected positions
        reg = reg.view(batch, 2, -1).permute(0, 2, 1)
        wh = wh.view(batch, 2, -1).permute(0, 2, 1)
        inds_exp = inds.unsqueeze(2).expand(batch, inds.shape[1], 2).long()

        reg_k = torch.gather(reg, 1, inds_exp)
        wh_k = torch.gather(wh, 1, inds_exp)
        wh_k = torch.clamp(wh_k, min=0)

        # Apply offset and build boxes
        xs = xs + reg_k[:, :, 0]
        ys = ys + reg_k[:, :, 1]

        bboxes = torch.zeros(batch, inds.shape[1], 4, device=hm.device)
        bboxes[:, :, 0] = xs - wh_k[:, :, 0] / 2
        bboxes[:, :, 1] = ys - wh_k[:, :, 1] / 2
        bboxes[:, :, 2] = xs + wh_k[:, :, 0] / 2
        bboxes[:, :, 3] = ys + wh_k[:, :, 1] / 2

        # Apply threshold
        mask = scores > threshold
        
        return bboxes[mask], scores[mask], class_ids[mask]

    def postprocess(self, raw_output, original_image=None) -> np.ndarray:
        """
        Convert raw CenterNet output into standard CWS [N, 6] array
        
        Args:
            raw_output (dict): Output from CenterNet model
                Keys: 'hm' [B,num_classes,H,W], 'wh' [B,2,H,W], 'reg' [B,2,H,W]
            original_image: Original image size (used for scaling)
            
        Returns:
            np.ndarray of shape [N, 6]: [x1, y1, x2, y2, score, class_id]
        """
        # Decode CenterNet outputs
        boxes, scores, class_ids = self.decode_centernet(
            raw_output['hm'],
            raw_output['wh'],
            raw_output['reg'],
            threshold=self.confidence_threshold,
            keep_top_k=200
        )

        if boxes.shape[0] == 0:
            return np.empty((0, 6), dtype=np.float32)

        # Scale boxes from heatmap space to image space
        boxes = boxes * self.scale_ratio
        
        # Clamp to image bounds
        boxes = torch.clamp(boxes, min=0)

        # Convert to numpy
        boxes = boxes.cpu().numpy()
        scores = scores.cpu().numpy()
        class_ids = class_ids.cpu().numpy()

        # Build [N, 6] array: [x1, y1, x2, y2, score, class_id]
        detections = np.column_stack([boxes, scores, class_ids]).astype(np.float32)
        
        return detections

    def detect(self, image) -> np.ndarray:
        """
        Run the full detection pipeline on a single PIL Image
        
        Args:
            image: PIL Image (RGB)
            
        Returns:
            np.ndarray of shape [N, 6]: [x1, y1, x2, y2, score, class_id]
        """
        # Preprocess image
        img_tensor = self.preprocess(image)

        # Run inference
        with torch.no_grad():
            raw_output = self.model(img_tensor.unsqueeze(0))

        # Postprocess to standard format
        return self.postprocess(raw_output)