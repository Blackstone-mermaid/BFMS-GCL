"""
models/gccm.py

Global Context Cross-Modal Module (GCCM)

Paper-faithful implementation of Algorithm 1 from
"Global Context Cross-Modal Adaptive Contrastive Learning (GCMACL)"
"""

import torch
import torch.nn as nn

from configs.config import ModelConfig


class GCCM(nn.Module):
    """
    Global Context Cross-Modal Module (GCCM)

    Inputs
    ------
    text_features : Tensor
        Shape: (B, L, D)

    image_features : Tensor
        Shape: (B, N, D)

    Outputs
    -------
    refined_text : Tensor
        Shape: (B, L, D)

    refined_image : Tensor
        Shape: (B, N, D)
    """

    def __init__(self):
        super().__init__()

        dim = ModelConfig.HIDDEN_DIM

        ####################################################
        # Shared Projection
        ####################################################

        self.text_projection = nn.Linear(dim, dim)
        self.image_projection = nn.Linear(dim, dim)

        ####################################################
        # Bidirectional Cross Attention
        ####################################################

        self.text_cross_attention = nn.MultiheadAttention(
            embed_dim=dim,
            num_heads=ModelConfig.NUM_HEADS,
            dropout=ModelConfig.DROPOUT,
            batch_first=True
        )

        self.image_cross_attention = nn.MultiheadAttention(
            embed_dim=dim,
            num_heads=ModelConfig.NUM_HEADS,
            dropout=ModelConfig.DROPOUT,
            batch_first=True
        )

        ####################################################
        # Temperature
        ####################################################

        self.temperature = ModelConfig.TEMPERATURE

        ####################################################
        # Layer Normalization
        ####################################################

        self.text_norm = nn.LayerNorm(dim)
        self.image_norm = nn.LayerNorm(dim)

    ########################################################

    def adaptive_confidence(self, attention_weights):
        """
        Compute adaptive confidence (Algorithm 1)

        Parameters
        ----------
        attention_weights
            Text : (B, L, L+N)
            Image: (B, N, L+N)

        Returns
        -------
        alpha
            Text : (B, L, 1)
            Image: (B, N, 1)
        """

        confidence = attention_weights.max(dim=-1).values

        alpha = torch.sigmoid(
            confidence / self.temperature
        )

        return alpha.unsqueeze(-1)

    ########################################################

    def forward(
        self,
        text_features,
        image_features
    ):
        """
        Forward Pass

        Parameters
        ----------
        text_features
            (B, L, D)

        image_features
            (B, N, D)

        Returns
        -------
        refined_text
            (B, L, D)

        refined_image
            (B, N, D)
        """

        ####################################################
        # Shared Projection
        ####################################################

        text = self.text_projection(text_features)
        image = self.image_projection(image_features)

        ####################################################
        # Global Context
        # G = Concat(Text, Image)
        ####################################################

        global_context = torch.cat(
            [text, image],
            dim=1
        )

        ####################################################
        # Text -> Global Context
        ####################################################

        text_context, text_attention = self.text_cross_attention(
            query=text,
            key=global_context,
            value=global_context,
            need_weights=True,
            average_attn_weights=True
        )

        ####################################################
        # Image -> Global Context
        ####################################################

        image_context, image_attention = self.image_cross_attention(
            query=image,
            key=global_context,
            value=global_context,
            need_weights=True,
            average_attn_weights=True
        )

        ####################################################
        # Adaptive Confidence
        ####################################################

        text_alpha = self.adaptive_confidence(text_attention)
        image_alpha = self.adaptive_confidence(image_attention)

        ####################################################
        # Adaptive Residual Fusion
        #
        # Algorithm 1
        #
        # H = α * H_cross + (1 - α) * H_original
        ####################################################

        text_residual = torch.clamp(
            1.0 - text_alpha,
            min=0.0,
            max=1.0
        )

        image_residual = torch.clamp(
            1.0 - image_alpha,
            min=0.0,
            max=1.0
        )

        refined_text = (
            text_alpha * text_context +
            text_residual * text
        )

        refined_image = (
            image_alpha * image_context +
            image_residual * image
        )

        ####################################################
        # Layer Normalization
        ####################################################

        refined_text = self.text_norm(refined_text)
        refined_image = self.image_norm(refined_image)

        return refined_text, refined_image