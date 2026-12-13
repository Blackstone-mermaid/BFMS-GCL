"""
models/image_encoder.py

Swin Transformer Image Encoder

Paper-faithful implementation for GCMACL.

Returns:
    Patch embeddings

Output Shape:
    (B, N, D)
"""

import torch
import torch.nn as nn
import timm

from configs.config import ModelConfig


class ImageEncoder(nn.Module):
    """
    Swin Transformer Image Encoder

    Input
    -----
    images : (B, 3, H, W)

    Output
    ------
    image_features : (B, N, D)
    """

    def __init__(self):
        super().__init__()

        ####################################################
        # Swin Transformer Backbone
        ####################################################

        self.encoder = timm.create_model(
            ModelConfig.IMAGE_MODEL,
            pretrained=True,
            num_classes=0,
            global_pool=""
                )
        ####################################################
        # Freeze Swin Backbone
        ####################################################

        for param in self.encoder.parameters():
            param.requires_grad = False

        ####################################################
        # Backbone Output Dimension
        ####################################################

        self.hidden_size = self.encoder.num_features

        ####################################################
        # Projection to Shared Feature Space
        ####################################################

        self.projection = nn.Linear(
            self.hidden_size,
            ModelConfig.HIDDEN_DIM
        )

        ####################################################
        # Normalization
        ####################################################

        self.layer_norm = nn.LayerNorm(
            ModelConfig.HIDDEN_DIM
        )

        ####################################################
        # Dropout
        ####################################################

        self.dropout = nn.Dropout(
            ModelConfig.DROPOUT
        )

    ########################################################

    def forward(self, images):
        """
        Parameters
        ----------
        images : Tensor
            Shape: (B, 3, H, W)

        Returns
        -------
        image_features : Tensor
            Shape: (B, N, D)
        """

        ####################################################
        # Swin Forward
        ####################################################

        features = self.encoder.forward_features(images)

        ####################################################
        # Convert Swin Output to (B, N, C)
        ####################################################

        if features.dim() == 4:

            # Case 1: (B, H, W, C)
            if features.shape[-1] == self.hidden_size:

                B, H, W, C = features.shape

                features = features.reshape(
                    B,
                    H * W,
                    C
                )

            # Case 2: (B, C, H, W)
            elif features.shape[1] == self.hidden_size:

                features = (
                    features
                    .flatten(2)
                    .transpose(1, 2)
                    .contiguous()
                )

            else:
                raise RuntimeError(
                    f"Unexpected Swin output shape: {features.shape}"
                )

        elif features.dim() == 3:
            # Already (B, N, C)
            pass

        else:
            raise RuntimeError(
                f"Unsupported Swin output dimensions: {features.shape}"
            )

        ####################################################
        # Projection
        ####################################################
        #print("Before projection:", features.dtype)
        #print("Projection weight:", self.projection.weight.dtype)

        features = self.projection(features)

        ####################################################
        # Layer Normalization
        ####################################################

        features = self.layer_norm(features)

        ####################################################
        # Dropout
        ####################################################

        features = self.dropout(features)

        return features