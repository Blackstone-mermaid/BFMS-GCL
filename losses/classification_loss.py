"""
losses/classification_loss.py

Classification Loss

Research Paper Implementation

Implements the standard Cross-Entropy Loss
used for multimodal sentiment classification.
"""

import torch
import torch.nn as nn


class ClassificationLoss(nn.Module):
    """
    Cross Entropy Classification Loss

    Inputs
    ------
    logits : (B, num_classes)

    labels : (B)

    Output
    ------
    classification_loss
    """

    def __init__(self):
        super().__init__()

        ####################################################
        # Cross Entropy Loss
        ####################################################

        self.criterion = nn.CrossEntropyLoss()

    def forward(
        self,
        logits,
        labels
    ):
        """
        Parameters
        ----------
        logits
            (B, num_classes)

        labels
            (B)

        Returns
        -------
        loss
        """

        loss = self.criterion(
            logits,
            labels
        )

        return loss