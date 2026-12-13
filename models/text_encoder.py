"""
models/text_encoder.py

DeBERTa-v3 Text Encoder

Paper-faithful implementation.

Returns:
    Token-level embeddings

Shape:
    (B, L, D)
"""

import torch.nn as nn
from transformers import AutoModel

from configs.config import ModelConfig


class TextEncoder(nn.Module):
    """
    DeBERTa-v3 Text Encoder

    Input
    -----
    input_ids : (B, L)
    attention_mask : (B, L)

    Output
    ------
    text_features : (B, L, D)
    """

    def __init__(self):
        super().__init__()

        ####################################################
        # Pretrained DeBERTa Backbone
        ####################################################

        self.encoder = AutoModel.from_pretrained(
            ModelConfig.TEXT_MODEL
                )
                ####################################################
        # Freeze DeBERTa Backbone
        ####################################################

        for param in self.encoder.parameters():
            param.requires_grad = False

        ####################################################
        # Backbone Output Dimension
        ####################################################

        self.hidden_size = self.encoder.config.hidden_size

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

    def forward(
        self,
        input_ids,
        attention_mask
    ):
        """
        Parameters
        ----------
        input_ids : Tensor
            Shape: (B, L)

        attention_mask : Tensor
            Shape: (B, L)

        Returns
        -------
        text_features : Tensor
            Shape: (B, L, D)
        """

        ####################################################
        # DeBERTa Forward
        ####################################################

        outputs = self.encoder(
            input_ids=input_ids,
            attention_mask=attention_mask,
            return_dict=True
        )

        ####################################################
        # Token-level Embeddings
        ####################################################

        text_features = outputs.last_hidden_state.float()

        ####################################################
        # Projection -> LayerNorm -> Dropout
        ####################################################

        text_features = self.projection(text_features)
        text_features = self.layer_norm(text_features)
        text_features = self.dropout(text_features)

        return text_features