"""
datasets/tokenizer.py

Tokenizer for the official MSED dataset.

Uses the same tokenizer as the pretrained
DeBERTa-v3 backbone.
"""

from transformers import AutoTokenizer

from configs.config import ModelConfig
from configs.config import DatasetConfig

from .text_utils import preprocess_text


class TextTokenizer:
    """
    Tokenizer wrapper for DeBERTa-v3.
    """

    def __init__(self):

        self.tokenizer = AutoTokenizer.from_pretrained(
            ModelConfig.TEXT_MODEL
        )

    def __call__(self, text):
        """
        Parameters
        ----------
        text : str

        Returns
        -------
        dict
            input_ids
            attention_mask
        """

        text = preprocess_text(text)

        encoding = self.tokenizer(

            text,

            padding="max_length",

            truncation=True,

            max_length=DatasetConfig.MAX_TEXT_LENGTH,

            return_tensors="pt",

        )

        return {

            "input_ids": encoding["input_ids"].squeeze(0).long(),

            "attention_mask": encoding["attention_mask"].squeeze(0).long(),

        }