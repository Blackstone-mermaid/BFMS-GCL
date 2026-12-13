"""
utils/logger.py

Training Logger

Research Paper Implementation

Logs training and validation metrics
to both the console and a CSV file.
"""

import os
import csv
from datetime import datetime

from configs.config import LoggerConfig


class Logger:
    """
    Logger class for training progress.
    """

    def __init__(
        self,
        log_dir=LoggerConfig.LOG_DIR,
        filename=LoggerConfig.LOG_FILE
    ):

        self.log_dir = log_dir

        os.makedirs(
            self.log_dir,
            exist_ok=True
        )

        self.log_file = os.path.join(
            self.log_dir,
            filename
        )

        ####################################################
        # Create CSV file with header
        ####################################################

        if not os.path.exists(self.log_file):

            with open(
                self.log_file,
                "w",
                newline=""
            ) as file:

                writer = csv.writer(file)

                writer.writerow([

                    "Timestamp",

                    "Epoch",

                    "Train Loss",

                    "Train Accuracy",

                    "Validation Loss",

                    "Validation Accuracy"

                ])

    ########################################################

    def log(

        self,

        epoch,

        train_loss,

        train_accuracy,

        validation_loss,

        validation_accuracy,

    ):
        """
        Log one epoch of training.
        """

        timestamp = datetime.now().strftime(
            "%Y-%m-%d %H:%M:%S"
        )

        ####################################################
        # Save to CSV
        ####################################################

        with open(
            self.log_file,
            "a",
            newline=""
        ) as file:

            writer = csv.writer(file)

            writer.writerow([

                timestamp,

                epoch,

                round(float(train_loss), 4),

                round(float(train_accuracy), 4),

                round(float(validation_loss), 4),

                round(float(validation_accuracy), 4)

            ])

        ####################################################
        # Print to Console
        ####################################################

        print("\n" + "=" * 60)

        print(f"Epoch                 : {epoch}")

        print(f"Train Loss            : {train_loss:.4f}")

        print(f"Train Accuracy        : {train_accuracy:.4f}")

        print(f"Validation Loss       : {validation_loss:.4f}")

        print(f"Validation Accuracy   : {validation_accuracy:.4f}")

        print("=" * 60)