"""
losses/acl.py

Adaptive Contrastive Learning (ACL)

Supports

1. Original GCMACL ACL
2. Proposed Hinge-Margin Adaptive ACL

Switch using

ModelConfig.USE_HINGE_ACL
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from configs.config import ModelConfig


class ACLLoss(nn.Module):

    def __init__(self):

        super().__init__()

        dim = ModelConfig.HIDDEN_DIM

        ####################################################
        # Learnable Temperature
        ####################################################

        self.temperature = nn.Parameter(
            torch.tensor(float(ModelConfig.TEMPERATURE))
        )

        ####################################################
        # Margin
        # (Used only for proposed ACL)
        ####################################################

        self.margin = ModelConfig.ACL_MARGIN

        ####################################################
        # Text Projection Head
        ####################################################

        self.text_projection = nn.Sequential(

            nn.Linear(dim, dim),

            nn.GELU(),

            nn.Dropout(ModelConfig.DROPOUT),

            nn.Linear(dim, dim)

        )

        ####################################################
        # Image Projection Head
        ####################################################

        self.image_projection = nn.Sequential(

            nn.Linear(dim, dim),

            nn.GELU(),

            nn.Dropout(ModelConfig.DROPOUT),

            nn.Linear(dim, dim)

        )

        ####################################################
        # Adaptive Modality Weights
        ####################################################

        self.modality_weights = nn.Parameter(

            torch.zeros(2)

        )

        ####################################################
        # Cross Entropy
        #
        # Per-sample loss is required for Hinge ACL.
        # Mean reduction is used for Original ACL.
        ####################################################

        self.cross_entropy = nn.CrossEntropyLoss(

            reduction="none"

        )

    ########################################################

    def forward(

        self,

        text_features,

        image_features

    ):
                ####################################################
        # Projection
        ####################################################

        text = self.text_projection(
            text_features
        )

        image = self.image_projection(
            image_features
        )

        ####################################################
        # Layer Normalization
        ####################################################

        text = F.layer_norm(
            text,
            text.shape[-1:]
        )

        image = F.layer_norm(
            image,
            image.shape[-1:]
        )

        ####################################################
        # L2 Normalization
        ####################################################

        text = F.normalize(
            text,
            p=2,
            dim=1
        )

        image = F.normalize(
            image,
            p=2,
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
            text,
            image.t()
        ) / temperature

        ####################################################
        # Labels
        ####################################################

        batch_size = similarity.size(0)

        targets = torch.arange(
            batch_size,
            device=similarity.device
        )

        ####################################################
        # Original GCMACL ACL
        ####################################################

        if not ModelConfig.USE_HINGE_ACL:

            loss_t2i = self.cross_entropy(
                similarity,
                targets
            ).mean()

            loss_i2t = self.cross_entropy(
                similarity.t(),
                targets
            ).mean()

            weights = F.softmax(
                self.modality_weights,
                dim=0
            )

            loss = (

                weights[0] * loss_t2i

                +

                weights[1] * loss_i2t

            )

            return loss

        ####################################################
        # Proposed Hinge-Margin ACL
        ####################################################

        loss_t2i = self.cross_entropy(
            similarity,
            targets
        )

        loss_i2t = self.cross_entropy(
            similarity.t(),
            targets
        )

        ####################################################
        # Positive similarities
        ####################################################

        positive = similarity.diag()

        ####################################################
        # Text -> Image Hard Negatives
        ####################################################

        negative_t2i = similarity.clone()

        negative_t2i.fill_diagonal_(-1e9)

        hard_negative_t2i = negative_t2i.max(
            dim=1
        ).values

        margin_t2i = (

            positive

            -

            hard_negative_t2i

        )

        weights_t2i = torch.exp(

            torch.clamp(

                self.margin - margin_t2i,

                min=0.0

            )

        )

        weights_t2i = weights_t2i / (

            weights_t2i.mean()

            + 1e-8

        )

        ####################################################
        # Image -> Text Hard Negatives
        ####################################################

        negative_i2t = similarity.t().clone()

        negative_i2t.fill_diagonal_(-1e9)

        hard_negative_i2t = negative_i2t.max(
            dim=1
        ).values

        margin_i2t = (

            positive

            -

            hard_negative_i2t

        )

        weights_i2t = torch.exp(

            torch.clamp(

                self.margin - margin_i2t,

                min=0.0

            )

        )

        weights_i2t = weights_i2t / (

            weights_i2t.mean()

            + 1e-8

        )

        ####################################################
        # Weighted Contrastive Loss
        ####################################################

        loss_t2i = (

            loss_t2i

            *

            weights_t2i

        ).mean()

        loss_i2t = (

            loss_i2t

            *

            weights_i2t

        ).mean()

        ####################################################
        # Adaptive Modality Weighting
        ####################################################

        modality_weights = F.softmax(

            self.modality_weights,

            dim=0

        )

        ####################################################
        # Final ACL Loss
        ####################################################

        loss = (

            modality_weights[0]

            *

            loss_t2i

            +

            modality_weights[1]

            *

            loss_i2t

        )

        return loss