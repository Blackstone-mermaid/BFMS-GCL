"""
datasets/transforms.py

Image transformations for the official MSED dataset.

Contains

1. Main transforms used by GCMACL
2. SSL transforms used for Image Self-Supervised Learning
"""

from torchvision import transforms

from configs.config import DatasetConfig


############################################################
# Main Image Transform
############################################################

def get_image_transforms(train=True):
    """
    Image preprocessing for GCMACL.

    Parameters
    ----------
    train : bool

    Returns
    -------
    torchvision transform
    """

    image_size = DatasetConfig.IMAGE_SIZE

    if train:

        transform = transforms.Compose([

            transforms.Resize(
                (image_size, image_size)
            ),

            transforms.RandomHorizontalFlip(
                p=0.5
            ),

            transforms.ToTensor(),

            transforms.Normalize(

                mean=[0.485, 0.456, 0.406],

                std=[0.229, 0.224, 0.225],

            ),

        ])

    else:

        transform = transforms.Compose([

            transforms.Resize(
                (image_size, image_size)
            ),

            transforms.ToTensor(),

            transforms.Normalize(

                mean=[0.485, 0.456, 0.406],

                std=[0.229, 0.224, 0.225],

            ),

        ])

    return transform


############################################################
# SSL Transform
############################################################

def get_ssl_transform():
    """
    Creates two different augmented views of the
    same image for Image Self-Supervised Learning.

    Returns
    -------
    torchvision transform
    """

    image_size = DatasetConfig.IMAGE_SIZE

    transform = transforms.Compose([

        ####################################################
        # Random Crop
        ####################################################

        transforms.RandomResizedCrop(

            image_size,

            scale=(0.8, 1.0)

        ),

        ####################################################
        # Flip
        ####################################################

        transforms.RandomHorizontalFlip(

            p=0.5

        ),

        ####################################################
        # Color Augmentation
        ####################################################

        transforms.ColorJitter(

            brightness=0.4,

            contrast=0.4,

            saturation=0.4,

            hue=0.1

        ),

        ####################################################
        # Random Gray
        ####################################################

        transforms.RandomGrayscale(

            p=0.2

        ),

        ####################################################
        # Gaussian Blur
        ####################################################

        transforms.GaussianBlur(

            kernel_size=3,

            sigma=(0.1, 2.0)

        ),

        ####################################################
        # Tensor
        ####################################################

        transforms.ToTensor(),

        ####################################################
        # Normalize
        ####################################################

        transforms.Normalize(

            mean=[0.485, 0.456, 0.406],

            std=[0.229, 0.224, 0.225]

        )

    ])

    return transform