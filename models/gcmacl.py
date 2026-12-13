"""
models/gcmacl.py

Complete GCMACL Network

Research paper implementation
+ Bilinear Feature Fusion
+ Sample-Adaptive ACL
+ Image Self-Supervised Learning (SSL)
"""

import torch
import torch.nn as nn

from configs.config import ModelConfig

from .text_encoder import TextEncoder
from .image_encoder import ImageEncoder
from .region_encoder import RegionEncoder
from .feature_fusion import FeatureFusion
from .gccm import GCCM
from .sfr import SFR
from .classifier import Classifier

from losses.acl import ACLLoss
from losses.ssl_loss import ImageSSLLoss

class GCMACL(nn.Module):
    """
    Global Context-aware Cross-modal
    Adaptive Contrastive Learning Network
    """

    def __init__(self):

        super().__init__()

        ####################################################
        # Encoders
        ####################################################

        self.text_encoder = TextEncoder()

        self.image_encoder = ImageEncoder()

        self.region_encoder = RegionEncoder()

        ####################################################
        # Feature Fusion
        ####################################################

        self.feature_fusion = FeatureFusion()

        ####################################################
        # GCCM
        ####################################################

        self.gccm = GCCM()

        ####################################################
        # SFR
        ####################################################

        self.sfr = SFR()

        ####################################################
        # Classifier
        ####################################################

        self.classifier = Classifier()

        ####################################################
        # Losses
        ####################################################

        self.acl_loss = ACLLoss()

        self.ssl_loss = ImageSSLLoss()

    ########################################################

    def forward(

        self,

        input_ids,

        attention_mask,

        images,

        image_ssl_1=None,

        image_ssl_2=None,

        labels=None

    ):

        ####################################################
        # TEXT ENCODER
        ####################################################

        text_features = self.text_encoder(

            input_ids,

            attention_mask

        )

        ####################################################
        # IMAGE ENCODER
        ####################################################

        patch_features = self.image_encoder(

            images

        )

        ####################################################
        # REGION ENCODER
        ####################################################

        region_features = self.region_encoder(

            images

        )

        ####################################################
        # FEATURE FUSION
        ####################################################

        image_features = self.feature_fusion(

            patch_features,

            region_features

        )

        ####################################################
        # GCCM
        ####################################################

        refined_text, refined_image = self.gccm(

            text_features,

            image_features

        )

        ####################################################
        # SFR
        ####################################################

        text_embedding, image_embedding = self.sfr(

            refined_text,

            refined_image

        )

        ####################################################
        # CLASSIFIER
        ####################################################

        logits = self.classifier(

            text_embedding,

            image_embedding

        )

        ####################################################
        # Default Losses
        ####################################################

        acl_loss = torch.tensor(

            0.0,

            device=images.device

        )

        ssl_loss = torch.tensor(

            0.0,

            device=images.device

        )

        ####################################################
        # Compute Auxiliary Losses
        # (Training Only)
        ####################################################

        if self.training:

            ################################################
            # Adaptive ACL
            ################################################

            acl_loss = self.acl_loss(

                text_embedding,

                image_embedding

            )

            ################################################
            # Image SSL
            ################################################

            if (
                ModelConfig.USE_SSL
                and
                image_ssl_1 is not None
                and
                image_ssl_2 is not None
            ):

                ssl_feature_1 = self.image_encoder(
                    image_ssl_1
                ).mean(dim=1)

                ssl_feature_2 = self.image_encoder(
                    image_ssl_2
                ).mean(dim=1)

                ssl_loss = self.ssl_loss(
                    ssl_feature_1,
                    ssl_feature_2
                )

            else:

                ssl_loss = torch.tensor(
                    0.0,
                    device=images.device
                )

        ####################################################
        # Always Return Dictionary
        ####################################################

        return {

            "logits": logits,

            "contrastive_loss": acl_loss,

            "ssl_loss": ssl_loss,

            "text_embedding": text_embedding,

            "image_embedding": image_embedding

        }