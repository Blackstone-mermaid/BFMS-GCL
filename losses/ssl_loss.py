"""
losses/ssl_loss.py

Image Self-Supervised Contrastive Loss (InfoNCE)

This loss encourages two augmented views of the
same image to have similar embeddings while
pushing apart embeddings of different images.

Input
-----
view1 : (B, D)

view2 : (B, D)

Output
------
ssl_loss : scalar
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from configs.config import ModelConfig


class ImageSSLLoss(nn.Module):
    """
    Image Self-Supervised Contrastive Loss

    Inputs
    ------
    view1 : (B, D)

    view2 : (B, D)

    Returns
    -------
    loss : scalar
    """

    def __init__(self):
        super().__init__()

        ####################################################
        # Learnable Temperature
        ####################################################

        self.temperature = nn.Parameter(
            torch.tensor(float(ModelConfig.SSL_TEMPERATURE))
        )

        ####################################################
        # Projection Head
        ####################################################

        dim = ModelConfig.HIDDEN_DIM

        self.projector = nn.Sequential(

            nn.Linear(dim, dim),

            nn.GELU(),

            nn.Dropout(ModelConfig.DROPOUT),

            nn.Linear(dim, dim)

        )

        ####################################################
        # Cross Entropy
        ####################################################

        self.cross_entropy = nn.CrossEntropyLoss()

    ########################################################

    def forward(
        self,
        view1,
        view2
    ):

        ####################################################
        # Projection
        ####################################################

        z1 = self.projector(view1)

        z2 = self.projector(view2)

        ####################################################
        # Layer Normalization
        ####################################################

        z1 = F.layer_norm(
            z1,
            z1.shape[-1:]
        )

        z2 = F.layer_norm(
            z2,
            z2.shape[-1:]
        )

        ####################################################
        # L2 Normalization
        ####################################################

        z1 = F.normalize(
            z1,
            dim=1
        )

        z2 = F.normalize(
            z2,
            dim=1
        )

        ####################################################
        # Stable Temperature
        ####################################################

        temperature = torch.clamp(
            self.temperature,
            min=1e-6
        )

        ####################################################
        # Similarity Matrix
        ####################################################

        similarity = torch.mm(
            z1,
            z2.t()
        )

        similarity = similarity / temperature

        ####################################################
        # Positive Pair Labels
        ####################################################

        targets = torch.arange(
            similarity.size(0),
            device=similarity.device
        )

        ####################################################
        # Bidirectional InfoNCE
        ####################################################

        loss12 = self.cross_entropy(
            similarity,
            targets
        )

        loss21 = self.cross_entropy(
            similarity.t(),
            targets
        )

        ####################################################
        # Final SSL Loss
        ####################################################

        loss = 0.5 * (loss12 + loss21)

        return loss