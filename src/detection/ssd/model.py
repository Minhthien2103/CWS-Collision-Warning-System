"""
SSD300 Model – VGG16 backbone.

Architecture:
  • conv4_3  → 38×38, 512 ch  (4 anchors)
  • conv7    → 19×19, 1024 ch (6 anchors)
  • conv8_2  → 10×10, 512 ch  (6 anchors)
  • conv9_2  →  5×5,  256 ch  (6 anchors)
  • conv10_2 →  3×3,  256 ch  (4 anchors)
  • conv11_2 →  1×1,  256 ch  (4 anchors)
Total anchors: 8732
"""

import torch
import torch.nn as nn
import torchvision
from typing import Tuple

from . import config as cfg


class SSD300(nn.Module):
    """Single Shot MultiBox Detector with VGG16 backbone."""

    FEATURE_CHANNELS = [512, 1024, 512, 256, 256, 256]

    def __init__(self, num_classes: int) -> None:
        super().__init__()
        self.num_classes = num_classes

        self.conv4_3, self.conv5 = self._build_vgg_backbone()
        self.conv6, self.conv7 = self._build_atrous_layers()
        self.extra = self._build_extras()
        self.loc_heads, self.conf_heads = self._build_prediction_heads()

        self._init_extra_weights()

    # ── Private Build Methods ──────────────────────────────────────────

    def _build_vgg_backbone(self) -> Tuple[nn.Sequential, nn.Sequential]:
        vgg = torchvision.models.vgg16(weights="IMAGENET1K_V1")
        features = list(vgg.features.children())
        conv4_3 = nn.Sequential(*features[:23])   # -> 512 ch, 38x38
        conv5   = nn.Sequential(*features[23:30]) # pool + conv5
        return conv4_3, conv5

    def _build_atrous_layers(self) -> Tuple[nn.Sequential, nn.Sequential]:
        conv6 = nn.Sequential(
            nn.Conv2d(512, 1024, kernel_size=3, padding=6, dilation=6),
            nn.ReLU(inplace=True),
        )
        conv7 = nn.Sequential(
            nn.Conv2d(1024, 1024, kernel_size=1),
            nn.ReLU(inplace=True),
        )
        return conv6, conv7

    def _build_extras(self) -> nn.ModuleList:
        return nn.ModuleList([
            # conv8_2: 10x10
            nn.Sequential(
                nn.Conv2d(1024, 256, kernel_size=1), nn.ReLU(inplace=True),
                nn.Conv2d(256,  512, kernel_size=3, stride=2, padding=1), nn.ReLU(inplace=True),
            ),
            # conv9_2: 5x5
            nn.Sequential(
                nn.Conv2d(512, 128, kernel_size=1), nn.ReLU(inplace=True),
                nn.Conv2d(128, 256, kernel_size=3, stride=2, padding=1), nn.ReLU(inplace=True),
            ),
            # conv10_2: 3x3
            nn.Sequential(
                nn.Conv2d(256, 128, kernel_size=1), nn.ReLU(inplace=True),
                nn.Conv2d(128, 256, kernel_size=3), nn.ReLU(inplace=True),
            ),
            # conv11_2: 1x1
            nn.Sequential(
                nn.Conv2d(256, 128, kernel_size=1), nn.ReLU(inplace=True),
                nn.Conv2d(128, 256, kernel_size=3), nn.ReLU(inplace=True),
            ),
        ])

    def _build_prediction_heads(self) -> Tuple[nn.ModuleList, nn.ModuleList]:
        loc_heads  = nn.ModuleList()
        conf_heads = nn.ModuleList()
        num_anchors = cfg.NUM_ANCHORS

        for ch, na in zip(self.FEATURE_CHANNELS, num_anchors):
            loc_heads.append(nn.Conv2d(ch, na * 4, kernel_size=3, padding=1))
            conf_heads.append(nn.Conv2d(ch, na * self.num_classes, kernel_size=3, padding=1))

        return loc_heads, conf_heads

    # ── Initialization ────────────────────────────────────────────────

    def _init_extra_weights(self):
        """Xavier-init extra layers and prediction heads."""
        for module in (*self.extra, *self.loc_heads, *self.conf_heads):
            for layer in module.modules() if hasattr(module, "modules") else [module]:
                if isinstance(layer, nn.Conv2d):
                    nn.init.xavier_uniform_(layer.weight)
                    if layer.bias is not None:
                        nn.init.zeros_(layer.bias)

    # ── Forward ────────────────────────────────────────────────

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            x: (B, 3, 300, 300)
        Returns:
            locs  : (B, 8732, 4)
            confs : (B, 8732, num_classes)
        """
        features = []

        x = self.conv4_3(x)     # (B, 512, 38, 38)
        features.append(x)

        x = self.conv5(x)
        x = self.conv6(x)        # (B, 1024, 19, 19)
        x = self.conv7(x)
        features.append(x)

        for layer in self.extra:
            x = layer(x)
            features.append(x)

        locs, confs = [], []
        for i, feat in enumerate(features):
            B = feat.size(0)
            loc  = self.loc_heads[i](feat).permute(0, 2, 3, 1).contiguous().view(B, -1, 4)
            conf = self.conf_heads[i](feat).permute(0, 2, 3, 1).contiguous().view(B, -1, self.num_classes)
            locs.append(loc)
            confs.append(conf)

        locs  = torch.cat(locs,  dim=1)   # (B, 8732, 4)
        confs = torch.cat(confs, dim=1)   # (B, 8732, num_classes)
        return locs, confs


def get_model(num_classes: int) -> SSD300:
    """Instantiate and return an SSD300 model."""
    return SSD300(num_classes=num_classes)
