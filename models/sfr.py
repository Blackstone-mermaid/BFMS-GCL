"""
models/sfr.py

Sentiment Feature Refinement (SFR)

Paper-faithful implementation of Algorithm 2.

Input:
    text_features  : (B,L,D)
    image_features : (B,N,D)

Output:
    text_embedding  : (B,D)
    image_embedding : (B,D)
"""

import torch
import torch.nn as nn

from configs.config import ModelConfig


class FeatureRefinement(nn.Module):
    """
    Shared refinement block used for
    TXFE and VSFE.
    """

    def __init__(self):
        super().__init__()

        dim = ModelConfig.HIDDEN_DIM

        ####################################################
        # Global Pooling
        ####################################################

        self.avg_pool = nn.AdaptiveAvgPool1d(1)
        self.max_pool = nn.AdaptiveMaxPool1d(1)

        ####################################################
        # Hybrid Descriptor
        ####################################################

        self.gate = nn.Sequential(

            nn.Linear(dim * 2, dim),

            nn.ReLU(inplace=True),

            nn.Dropout(ModelConfig.DROPOUT),

            nn.Linear(dim, dim),

            nn.Sigmoid()

        )

        ####################################################
        # Feature Projection
        ####################################################

        self.projection = nn.Sequential(

            nn.Linear(dim, dim),

            nn.GELU(),

            nn.Dropout(ModelConfig.DROPOUT)

        )

        ####################################################
        # LayerNorm
        ####################################################

        self.norm = nn.LayerNorm(dim)

    ########################################################

    def forward(self, features):
        """
        features:
            (B,Seq,D)

        returns:
            (B,D)
        """

        ##########################################
        # (B,Seq,D) -> (B,D,Seq)
        ##########################################

        x = features.transpose(1, 2)

        ##########################################
        # Hybrid Descriptor
        ##########################################

        avg_pool = self.avg_pool(x).squeeze(-1)

        max_pool = self.max_pool(x).squeeze(-1)

        descriptor = torch.cat(
            [avg_pool, max_pool],
            dim=-1
        )

        ##########################################
        # Adaptive Gate
        ##########################################

        gate = self.gate(descriptor)

        ##########################################
        # Feature Enhancement
        ##########################################

        enhanced = gate * max_pool + (1.0 - gate) * avg_pool

        ##########################################
        # Projection
        ##########################################

        enhanced = self.projection(enhanced)

        ##########################################
        # Residual Enhancement
        ##########################################

        enhanced = enhanced + avg_pool

        ##########################################
        # LayerNorm
        ##########################################

        enhanced = self.norm(enhanced)

        return enhanced


############################################################


class SFR(nn.Module):
    """
    Sentiment Feature Refinement

    Implements

        TXFE
        VSFE

    separately.
    """

    def __init__(self):
        super().__init__()

        ####################################################
        # Text Feature Enhancement
        ####################################################

        self.text_refinement = FeatureRefinement()

        ####################################################
        # Visual Feature Enhancement
        ####################################################

        self.image_refinement = FeatureRefinement()

    ########################################################

    def forward(
        self,
        text_features,
        image_features
    ):

        text_embedding = self.text_refinement(
            text_features
        )

        image_embedding = self.image_refinement(
            image_features
        )

        return text_embedding, image_embedding