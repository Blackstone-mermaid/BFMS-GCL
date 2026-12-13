"""
utils/seed.py

Random Seed Utility

Research Paper Implementation

Sets random seeds for reproducibility.
"""

import random
import numpy as np
import torch


def set_seed(seed: int = 42):
    """
    Set random seed for reproducibility.

    Parameters
    ----------
    seed : int
        Random seed value.
    """

    ####################################################
    # Python
    ####################################################

    random.seed(seed)

    ####################################################
    # NumPy
    ####################################################

    np.random.seed(seed)

    ####################################################
    # PyTorch (CPU)
    ####################################################

    torch.manual_seed(seed)

    ####################################################
    # PyTorch (GPU)
    ####################################################

    if torch.cuda.is_available():

        torch.cuda.manual_seed(seed)

        torch.cuda.manual_seed_all(seed)

    ####################################################
    # CuDNN
    ####################################################

    torch.backends.cudnn.deterministic = True

    torch.backends.cudnn.benchmark = False

    ####################################################
    # Print
    ####################################################

    print(f"\nRandom Seed Set to {seed}")