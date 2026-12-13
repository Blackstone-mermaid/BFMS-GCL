"""
utils/metrics.py

Evaluation Metrics

Research paper implementation.
"""

import numpy as np

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report,
)


class Metrics:
    """
    Evaluation Metrics
    """

    def __init__(self):

        self.reset()

    ########################################################

    def reset(self):

        self.predictions = []

        self.labels = []

    ########################################################

    def update(
        self,
        logits,
        labels
    ):

        predictions = logits.argmax(dim=1)

        self.predictions.extend(
            predictions.detach().cpu().numpy()
        )

        self.labels.extend(
            labels.detach().cpu().numpy()
        )

    ########################################################

    def compute(self):

        predictions = np.array(self.predictions)

        labels = np.array(self.labels)

        return calculate_metrics(
            labels,
            predictions
        )

    ########################################################

    def print_metrics(self):

        results = self.compute()

        print("\n========== Evaluation ==========\n")

        print(f"Accuracy : {results['accuracy']:.4f}")

        print(f"Precision: {results['precision']:.4f}")

        print(f"Recall   : {results['recall']:.4f}")

        print(f"F1 Score : {results['f1']:.4f}")

        print("\nConfusion Matrix\n")

        print(results["confusion_matrix"])

        print("\nClassification Report\n")

        print(results["classification_report"])


########################################################
# Standalone helper function
########################################################

def calculate_metrics(
    labels,
    predictions
):

    accuracy = accuracy_score(
        labels,
        predictions
    )

    precision = precision_score(
        labels,
        predictions,
        average="weighted",
        zero_division=0
    )

    recall = recall_score(
        labels,
        predictions,
        average="weighted",
        zero_division=0
    )

    f1 = f1_score(
        labels,
        predictions,
        average="weighted",
        zero_division=0
    )

    confusion = confusion_matrix(
        labels,
        predictions
    )

    report = classification_report(
        labels,
        predictions,
        digits=4,
        zero_division=0
    )

    return {

        "accuracy": accuracy,

        "precision": precision,

        "recall": recall,

        "f1": f1,

        "confusion_matrix": confusion,

        "classification_report": report

    }