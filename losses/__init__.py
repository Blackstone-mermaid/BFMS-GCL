"""
losses/__init__.py

Loss functions for the GCMACL research paper implementation.
"""

from .classification_loss import ClassificationLoss
from .acl import ACLLoss

__all__ = [
    "ClassificationLoss",
    "ACLLoss",
]