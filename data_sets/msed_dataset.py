"""
datasets/msed_dataset.py

PyTorch Dataset for the official MSED dataset.

Expected CSV columns:
    Title
    Caption
    Sentiment
    Emotion
    Desire
    Inference Sequence

Image folders:
    train/images/
    dev/images/
    test/images/

Outputs:
    image
    ssl_view1
    ssl_view2
    input_ids
    attention_mask
    label
"""

import os

import pandas as pd
import torch

from PIL import Image
from torch.utils.data import Dataset

from .tokenizer import TextTokenizer
from .transforms import get_ssl_transform


class MSEDDataset(Dataset):
    """
    Official MSED Dataset

    Returns
    -------
    {
        image,
        ssl_view1,
        ssl_view2,
        input_ids,
        attention_mask,
        label
    }
    """

    ##############################################

    def __init__(
        self,
        csv_file,
        image_dir,
        transform=None,
    ):

        self.data = pd.read_csv(csv_file)

        self.image_dir = image_dir

        ####################################################
        # Main Image Transform
        ####################################################

        self.transform = transform

        ####################################################
        # SSL Image Transform
        ####################################################

        self.ssl_transform = get_ssl_transform()

        ####################################################
        # Text Tokenizer
        ####################################################

        self.tokenizer = TextTokenizer()

        ####################################################
        # Sentiment Mapping
        ####################################################

        self.label_map = {

            "negative": 0,

            "neutral": 1,

            "positive": 2,

        }

    ##############################################

    def __len__(self):

        return len(self.data)

    ##############################################

    def __getitem__(self, idx):

        ####################################################
        # CSV Row
        ####################################################

        row = self.data.iloc[idx]

        ####################################################
        # Image
        #
        # Images are named:
        #
        # 1.jpg
        # 2.jpg
        # ...
        ####################################################

        image_name = f"{idx + 1}.jpg"

        image_path = os.path.join(

            self.image_dir,

            image_name,

        )

        image = Image.open(

            image_path

        ).convert("RGB")

        ####################################################
        # Main Image Transform
        ####################################################

        if self.transform:

            image_tensor = self.transform(image)

        else:

            image_tensor = image

        ####################################################
        # SSL Image Views
        #
        # Two independently augmented views
        # of the same image.
        ####################################################

        ssl_view1 = self.ssl_transform(image)

        ssl_view2 = self.ssl_transform(image)

        ####################################################
        # Text
        #
        # Paper uses textual information
        # associated with the image.
        #
        # We concatenate
        # Title + Caption.
        ####################################################

        title = str(row["Title"]).strip()

        caption = str(row["Caption"]).strip()

        text = title + " " + caption

        ####################################################
        # Tokenization
        ####################################################

        tokens = self.tokenizer(text)

        ####################################################
        # Label
        ####################################################

        sentiment = row["Sentiment"].lower()

        label = torch.tensor(

            self.label_map[sentiment],

            dtype=torch.long,

        )

        ####################################################
        # Return
        ####################################################

        return {

            "image": image_tensor,

            "ssl_view1": ssl_view1,

            "ssl_view2": ssl_view2,

            "input_ids": tokens["input_ids"],

            "attention_mask": tokens["attention_mask"],

            "label": label,

        }