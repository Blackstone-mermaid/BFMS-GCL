"""
models/feature_fusion.py

Feature Fusion Module

Supports

1. Original GCMACL Fusion (Concatenation + Linear)
2. Proposed Low-Rank Bilinear Fusion (MLB)

Switch using:

ModelConfig.USE_MLB
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from configs.config import ModelConfig


class FeatureFusion(nn.Module):

    def __init__(self):

        super().__init__()

        dim = ModelConfig.HIDDEN_DIM

        ####################################################
        # Original GCMACL Fusion
        ####################################################

        self.concat_fusion = nn.Sequential(

            nn.Linear(
                dim * 2,
                dim
            ),

            nn.LayerNorm(dim),

            nn.ReLU(),

            nn.Dropout(
                ModelConfig.DROPOUT
            )

        )

        ####################################################
        # Proposed MLB Fusion
        ####################################################

        rank = ModelConfig.MLB_DIM

        self.patch_projection = nn.Linear(
            dim,
            rank
        )

        self.region_projection = nn.Linear(
            dim,
            rank
        )

        self.output_projection = nn.Sequential(

            nn.Linear(
                rank,
                dim
            ),

            nn.LayerNorm(dim),

            nn.ReLU(),

            nn.Dropout(
                ModelConfig.DROPOUT
            )

        )

    ########################################################

    def forward(

        self,

        patch_features,

        region_features

    ):

        B, N, D = patch_features.shape

        _, R, _ = region_features.shape

        ####################################################
        # Match Sequence Length
        ####################################################

        if R > N:

            region_features = region_features[:, :N, :]

        elif R < N:

            padding = torch.zeros(

                B,

                N - R,

                D,

                device=region_features.device

            )

            region_features = torch.cat(

                [

                    region_features,

                    padding

                ],

                dim=1

            )

        ####################################################
        # Original GCMACL Fusion
        ####################################################

        if not ModelConfig.USE_MLB:

            fused = torch.cat(

                [

                    patch_features,

                    region_features

                ],

                dim=-1

            )

            fused = self.concat_fusion(

                fused

            )

            return fused

        ####################################################
        # Proposed MLB Fusion
        ####################################################

        patch = self.patch_projection(

            patch_features

        )

        region = self.region_projection(

            region_features

        )

        ####################################################
        # Hadamard Product
        ####################################################

        fused = patch * region

        ####################################################
        # Signed Square Root
        ####################################################

        fused = torch.sign(

            fused

        ) * torch.sqrt(

            torch.abs(fused) + 1e-10

        )

        ####################################################
        # L2 Normalization
        ####################################################

        fused = F.normalize(

            fused,

            dim=-1

        )

        ####################################################
        # Output Projection
        ####################################################

        fused = self.output_projection(

            fused

        )

        return fused