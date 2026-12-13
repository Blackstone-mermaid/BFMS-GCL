"""
models/classifier.py

Sentiment Classifier

Receives refined text and image features from SFR
and predicts the sentiment class.
"""

import torch
import torch.nn as nn

from configs.config import ModelConfig


class Classifier(nn.Module):
    """
    Sentiment Classifier

    Inputs
    ------
    text_feature
        (B,D)

    image_feature
        (B,D)

    Output
    ------
    logits
        (B,num_classes)
    """

    def __init__(self):
        super().__init__()

        dim = ModelConfig.HIDDEN_DIM

        num_classes = ModelConfig.NUM_CLASSES

        ####################################################
        # Feature Fusion
        ####################################################

        self.dropout = nn.Dropout(
            ModelConfig.DROPOUT
        )

        ####################################################
        # MLP Classifier
        ####################################################

        self.classifier = nn.Sequential(

            nn.Linear(
                dim * 2,
                dim
            ),

            nn.ReLU(),

            nn.Dropout(
                ModelConfig.DROPOUT
            ),

            nn.Linear(
                dim,
                num_classes
            )

        )

    ########################################################

    def forward(
        self,
        text_feature,
        image_feature
    ):
        """
        Parameters
        ----------
        text_feature
            (B,D)

        image_feature
            (B,D)

        Returns
        -------
        logits
            (B,num_classes)
        """

        ####################################################
        # Concatenate Features
        ####################################################

        fused_feature = torch.cat(

            [
                text_feature,
                image_feature
            ],

            dim=-1

        )

        fused_feature = self.dropout(
            fused_feature
        )

        ####################################################
        # Classification
        ####################################################

        logits = self.classifier(
            fused_feature
        )

        return logits