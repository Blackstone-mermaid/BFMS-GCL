"""
models/region_encoder.py

Improved Region Feature Encoder

Paper-compatible implementation.

Input:
    images
        (B,3,H,W)

Output:
    region_features
        (B,R,D)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision

from configs.config import ModelConfig


class RegionEncoder(nn.Module):

    def __init__(self):
        super().__init__()

        ####################################################
        # Faster R-CNN
        ####################################################

        self.detector = torchvision.models.detection.fasterrcnn_resnet50_fpn(
            weights="DEFAULT"
        )

        ####################################################
        # Freeze detector
        ####################################################

        for p in self.detector.parameters():
            p.requires_grad = False

        self.detector.eval()

        ####################################################
        # FPN channels
        ####################################################

        self.input_dim = 256

        ####################################################
        # Feature Refinement
        ####################################################

        self.refinement = nn.Sequential(

            nn.Conv2d(
                self.input_dim,
                self.input_dim,
                kernel_size=3,
                padding=1,
                bias=False
            ),

            nn.BatchNorm2d(
                self.input_dim
            ),

            nn.GELU()

        )

        ####################################################
        # Projection
        ####################################################

        self.projection = nn.Sequential(

            nn.Linear(
                self.input_dim,
                ModelConfig.HIDDEN_DIM
            ),

            nn.LayerNorm(
                ModelConfig.HIDDEN_DIM
            ),

            nn.Dropout(
                ModelConfig.DROPOUT
            )

        )

    ########################################################

    def forward(self, images):

        ####################################################
        # Backbone Features
        ####################################################

        with torch.no_grad():
            pyramid = self.detector.backbone(images)

        ####################################################
        # Multi-scale Fusion
        ####################################################

        target_size = pyramid["0"].shape[-2:]

        fused = 0

        levels = ["0", "1", "2", "3"]

        for level in levels:

            feature = pyramid[level]

            if feature.shape[-2:] != target_size:

                feature = F.interpolate(
                    feature,
                    size=target_size,
                    mode="bilinear",
                    align_corners=False
                )

            fused = fused + feature

        fused = fused / len(levels)

        ####################################################
        # Local refinement
        ####################################################

        fused = self.refinement(fused)

        ####################################################
        # Flatten
        ####################################################

        B, C, H, W = fused.shape

        # (B,256,H,W) -> (B,256,H*W)
        fused = fused.flatten(2)

        ####################################################
        # Adaptive Pooling
        # 3136 locations -> 49 region tokens
        ####################################################

        fused = F.adaptive_avg_pool1d(

            fused,

            output_size=49

        )

        ####################################################
        # (B,256,49) -> (B,49,256)
        ####################################################

        fused = fused.transpose(1, 2)

        ####################################################
        # Projection
        ####################################################

        region_features = self.projection(

            fused

        )

        return region_features