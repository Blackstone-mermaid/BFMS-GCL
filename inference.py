"""
inference.py

Inference Script

Research Paper Implementation

Predict sentiment for a single
image-text pair using the trained
GCMACL model.
"""

import torch
from PIL import Image
from torchvision import transforms
from transformers import AutoTokenizer

from configs.config import (
    ModelConfig,
    DatasetConfig,
)

from models import GCMACL
from utils.checkpoint import Checkpoint


############################################################
# Device
############################################################

device = torch.device(
    "cuda"
    if torch.cuda.is_available()
    else "cpu"
)


############################################################
# Label Mapping
############################################################

LABELS = {

    0: "Negative",

    1: "Neutral",

    2: "Positive"

}


############################################################
# Image Transform
############################################################

image_transform = transforms.Compose([

    transforms.Resize(

        (DatasetConfig.IMAGE_SIZE,
         DatasetConfig.IMAGE_SIZE)

    ),

    transforms.ToTensor(),

    transforms.Normalize(

        mean=[0.485, 0.456, 0.406],

        std=[0.229, 0.224, 0.225]

    )

])


############################################################
# Tokenizer
############################################################

tokenizer = AutoTokenizer.from_pretrained(

    ModelConfig.TEXT_MODEL

)


############################################################
# Load Model
############################################################

print("Loading Model...")

model = GCMACL().to(device)

checkpoint = Checkpoint()

model, _, _, _ = checkpoint.load(

    model=model,

    optimizer=None,

    filename="best_model.pth",

    device=device

)

model.eval()

print("Model Loaded Successfully")


############################################################
# Prediction Function
############################################################

@torch.no_grad()

def predict(

    image_path,

    text

):
    """
    Predict sentiment of one
    image-text pair.
    """

    ########################################################
    # Load Image
    ########################################################

    image = Image.open(

        image_path

    ).convert("RGB")

    image = image_transform(image)

    image = image.unsqueeze(0).to(device)

    ########################################################
    # Tokenize Text
    ########################################################

    encoding = tokenizer(

        text,

        padding="max_length",

        truncation=True,

        max_length=DatasetConfig.MAX_TEXT_LENGTH,

        return_tensors="pt"

    )

    input_ids = encoding["input_ids"].to(device)

    attention_mask = encoding["attention_mask"].to(device)

    ########################################################
    # Forward Pass
    ########################################################

    logits = model(

        input_ids=input_ids,

        attention_mask=attention_mask,

        images=image

    )

    ########################################################
    # Prediction
    ########################################################

    probabilities = torch.softmax(

        logits,

        dim=1

    )

    confidence, prediction = torch.max(

        probabilities,

        dim=1

    )

    prediction = prediction.item()

    confidence = confidence.item()

    ########################################################
    # Output
    ########################################################

    return {

        "label": LABELS[prediction],

        "confidence": confidence,

        "class_id": prediction

    }


############################################################
# Example
############################################################

if __name__ == "__main__":

    image_path = "sample.jpg"

    text = "The movie was fantastic and I really enjoyed it."

    result = predict(

        image_path,

        text

    )

    print("\nPrediction")

    print("-------------------------")

    print(f"Sentiment : {result['label']}")

    print(f"Confidence: {result['confidence']:.4f}")