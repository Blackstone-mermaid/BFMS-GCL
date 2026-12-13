"""
datasets/dataloader.py

Creates train, validation and test dataloaders
for the official MSED dataset.
"""

from torch.utils.data import DataLoader

from configs.config import DatasetConfig
from configs.config import TrainingConfig

from .msed_dataset import MSEDDataset
from .transforms import get_image_transforms


############################################################
# Train Loader
############################################################

def get_train_loader():

    dataset = MSEDDataset(

        csv_file=DatasetConfig.TRAIN_CSV,

        image_dir=DatasetConfig.TRAIN_IMAGE_DIR,

        transform=get_image_transforms(train=True),

    )

    return DataLoader(

        dataset,

        batch_size=TrainingConfig.BATCH_SIZE,

        shuffle=True,

        num_workers=DatasetConfig.NUM_WORKERS,

        pin_memory=DatasetConfig.PIN_MEMORY,

        drop_last=True,

        persistent_workers=DatasetConfig.NUM_WORKERS > 0,

    )


############################################################
# Validation Loader
############################################################

def get_valid_loader():

    dataset = MSEDDataset(

        csv_file=DatasetConfig.VALID_CSV,

        image_dir=DatasetConfig.VALID_IMAGE_DIR,

        transform=get_image_transforms(train=False),

    )

    return DataLoader(

        dataset,

        batch_size=TrainingConfig.BATCH_SIZE,

        shuffle=False,

        num_workers=DatasetConfig.NUM_WORKERS,

        pin_memory=DatasetConfig.PIN_MEMORY,

        persistent_workers=DatasetConfig.NUM_WORKERS > 0,

    )


############################################################
# Test Loader
############################################################

def get_test_loader():

    dataset = MSEDDataset(

        csv_file=DatasetConfig.TEST_CSV,

        image_dir=DatasetConfig.TEST_IMAGE_DIR,

        transform=get_image_transforms(train=False),

    )

    return DataLoader(

        dataset,

        batch_size=TrainingConfig.BATCH_SIZE,

        shuffle=False,

        num_workers=DatasetConfig.NUM_WORKERS,

        pin_memory=DatasetConfig.PIN_MEMORY,

        persistent_workers=DatasetConfig.NUM_WORKERS > 0,

    )