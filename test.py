"""
test.py

Evaluate the trained GCMACL model.

Paper-faithful implementation.
"""

import torch
from tqdm import tqdm

from configs.config import (
    CheckpointConfig,
)

from data_sets.dataloader import (
    get_test_loader,
)

from models.gcmacl import GCMACL

from utils.metrics import calculate_metrics

from utils.checkpoint import Checkpoint


############################################################
# Device
############################################################

device = torch.device(
    "cuda"
    if torch.cuda.is_available()
    else "cpu"
)

print(f"\nUsing Device : {device}")


############################################################
# Test Loader
############################################################

print("\nLoading Test Dataset...")

test_loader = get_test_loader()

print("Test Dataset Loaded Successfully")


############################################################
# Model
############################################################

print("\nLoading Model...")

model = GCMACL().to(device)

checkpoint = Checkpoint()

(
    model,
    _,
    _,
    epoch,
    best_accuracy,
) = checkpoint.load(

    model=model,

    optimizer=None,

    scheduler=None,

    filename=CheckpointConfig.BEST_MODEL,

    device=device

)

print(f"\nCheckpoint Loaded")
print(f"Epoch           : {epoch}")
print(f"Best Accuracy   : {best_accuracy:.4f}")


############################################################
# Evaluation
############################################################

@torch.no_grad()
def evaluate():

    model.eval()

    all_predictions = []

    all_labels = []

    progress_bar = tqdm(

        test_loader,

        desc="Testing",

        leave=False

    )

    for batch in progress_bar:

        ####################################################
        # Move Batch to GPU
        ####################################################

        images = batch["image"].to(device)

        input_ids = batch["input_ids"].to(device)

        attention_mask = batch["attention_mask"].to(device)

        labels = batch["label"].to(device)

        ####################################################
        # Forward
        ####################################################

        outputs = model(

            input_ids=input_ids,

            attention_mask=attention_mask,

            images=images

        )

        ####################################################
        # Predictions
        ####################################################

        predictions = torch.argmax(

            outputs["logits"],

            dim=1

        )

        all_predictions.extend(

            predictions.cpu().numpy()

        )

        all_labels.extend(

            labels.cpu().numpy()

        )

    ########################################################
    # Metrics
    ########################################################

    results = calculate_metrics(

        all_labels,

        all_predictions

    )

    ########################################################
    # Print Results
    ########################################################

    print("\n" + "=" * 60)

    print("Test Results")

    print("=" * 60)

    print(f"Accuracy  : {results['accuracy']:.4f}")

    print(f"Precision : {results['precision']:.4f}")

    print(f"Recall    : {results['recall']:.4f}")

    print(f"F1 Score  : {results['f1']:.4f}")

    print("\nConfusion Matrix")

    print(results["confusion_matrix"])

    print("\nClassification Report")

    print(results["classification_report"])

    print("=" * 60)


############################################################
# Main
############################################################

if __name__ == "__main__":

    evaluate()