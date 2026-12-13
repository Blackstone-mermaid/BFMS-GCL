"""
configs/config.py

Configuration file for the GCMACL research paper implementation.
"""

import os
import random
import numpy as np
import torch


############################################################
# Model Configuration
############################################################

class ModelConfig:
    """
    Model Architecture Configuration
    """

    ########################################################
    # Pretrained Models
    ########################################################

    TEXT_MODEL = "microsoft/deberta-v3-base"

    IMAGE_MODEL = "swin_base_patch4_window7_224"

    ########################################################
    # Shared Feature Dimension
    ########################################################

    HIDDEN_DIM = 768

    ########################################################
    # Bilinear Feature Fusion
    ########################################################

    MLB_DIM = 256

    ########################################################
    # Transformer
    ########################################################

    NUM_HEADS = 8

    ########################################################
    # Classification
    ########################################################

    NUM_CLASSES = 3

    ########################################################
    # Sample-Adaptive Contrastive Learning
    ########################################################

    ACL_MARGIN = 0.20

    TEMPERATURE = 0.07

    ########################################################
    # Self-Supervised Learning
    ########################################################
    ########################################################
    # Ablation Study
    ########################################################

    # False = Original GCMACL Concatenation Fusion
    # True = Proposed MLB Fusion

    USE_MLB = False


    # False = Original ACL
    # True = Proposed Hinge-Margin ACL

    USE_HINGE_ACL = True


    # False = Disable Image SSL
    # True = Enable Image SSL

    USE_SSL = True

    SSL_TEMPERATURE = 0.07

    ########################################################
    # Regularization
    ########################################################

    DROPOUT = 0.1


############################################################
# Training Configuration
############################################################

class TrainingConfig:
    """
    Training Hyperparameters
    """

    ########################################################
    # Training
    ########################################################

    EPOCHS = 10

    BATCH_SIZE = 32

    LEARNING_RATE = 2e-5

    WEIGHT_DECAY = 0.02

    ########################################################
    # Loss Weights
    ########################################################

    CONTRASTIVE_WEIGHT = 0.10

    SSL_WEIGHT = 0.05

    ########################################################
    # Gradient Clipping
    ########################################################

    GRAD_CLIP = 1.0

    ########################################################
    # Resume Training
    ########################################################

    RESUME_TRAINING = True

    ########################################################
    # Save checkpoint every N epochs
    ########################################################

    SAVE_EVERY = 1

    ########################################################
    # Random Seed
    ########################################################

    SEED = 42

    ########################################################
    # Device
    ########################################################

    DEVICE = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )


############################################################
# Dataset Configuration
############################################################

class DatasetConfig:
    """
    Dataset Configuration
    """
    ############################################################
# Dataset Configuration
############################################################

class DatasetConfig:

    IMAGE_SIZE = 224

    MAX_TEXT_LENGTH = 128

    NUM_WORKERS = 2

    PIN_MEMORY = torch.cuda.is_available()

    ##################################################
    # Train
    ##################################################

    TRAIN_CSV = "MSED/train/train.csv"

    TRAIN_IMAGE_DIR = "MSED/train/images"

    ##################################################
    # Validation
    ##################################################

    VALID_CSV = "MSED/dev/dev.csv"

    VALID_IMAGE_DIR = "MSED/dev/images"

    ##################################################
    # Test
    ##################################################

    TEST_CSV = "MSED/test/test.csv"

    TEST_IMAGE_DIR = "MSED/test/images"


############################################################
# Checkpoint Configuration
############################################################

class CheckpointConfig:
    """
    Checkpoint Settings
    """

    ########################################################
    # Folder
    ########################################################

    SAVE_DIR = "checkpoints"

    ########################################################
    # Checkpoints
    ########################################################

    BEST_MODEL = "best_model.pth"

    LAST_MODEL = "last_checkpoint.pth"

    FINAL_MODEL = "final_model.pth"


############################################################
# Logger Configuration
############################################################

class LoggerConfig:
    """
    Logging Configuration
    """

    LOG_DIR = "logs"

    LOG_FILE = "training_log.csv"


############################################################
# Reproducibility
############################################################

def set_seed(seed=TrainingConfig.SEED):
    """
    Set random seed.
    """

    random.seed(seed)

    np.random.seed(seed)

    torch.manual_seed(seed)

    torch.cuda.manual_seed_all(seed)

    torch.backends.cudnn.deterministic = True

    torch.backends.cudnn.benchmark = False