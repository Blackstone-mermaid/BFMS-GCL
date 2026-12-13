"""
utils/checkpoint.py

Checkpoint Utilities

Research paper implementation.
"""

import os
import torch

from configs.config import CheckpointConfig


############################################################
# Checkpoint Class
############################################################

class Checkpoint:

    def __init__(self, save_dir=CheckpointConfig.SAVE_DIR):

        self.save_dir = save_dir

        os.makedirs(self.save_dir, exist_ok=True)

    ########################################################

    def save(
        self,
        model,
        optimizer,
        scheduler,
        epoch,
        best_accuracy=0.0,
        filename=CheckpointConfig.BEST_MODEL
    ):

        checkpoint = {

            "epoch": epoch,

            "model_state_dict": model.state_dict(),

            "optimizer_state_dict": optimizer.state_dict(),

            "scheduler_state_dict": scheduler.state_dict(),

            "best_accuracy": best_accuracy

        }

        path = os.path.join(

            self.save_dir,

            filename

        )

        torch.save(

            checkpoint,

            path

        )

        print(f"\nCheckpoint saved -> {path}")

    ########################################################

    def load(
        self,
        model,
        optimizer=None,
        scheduler=None,
        filename=CheckpointConfig.LAST_MODEL,
        device="cpu"
    ):

        path = os.path.join(

            self.save_dir,

            filename

        )

        if not os.path.exists(path):

            print("\nNo checkpoint found.")

            return (

                model,

                optimizer,

                scheduler,

                0,

                0.0

            )

        checkpoint = torch.load(

            path,

            map_location=device

        )

        model.load_state_dict(

            checkpoint["model_state_dict"]

        )

        if optimizer is not None:

            optimizer.load_state_dict(

                checkpoint["optimizer_state_dict"]

            )

        if (

            scheduler is not None

            and

            "scheduler_state_dict" in checkpoint

        ):

            scheduler.load_state_dict(

                checkpoint["scheduler_state_dict"]

            )

        epoch = checkpoint.get(

            "epoch",

            0

        )

        best_accuracy = checkpoint.get(

            "best_accuracy",

            0.0

        )

        print(f"\nCheckpoint loaded -> {path}")

        return (

            model,

            optimizer,

            scheduler,

            epoch,

            best_accuracy

        )


############################################################
# Functional API
############################################################

def save_checkpoint(

    model,

    optimizer,

    scheduler,

    epoch,

    path,

    best_accuracy=0.0

):

    os.makedirs(

        os.path.dirname(path),

        exist_ok=True

    )

    checkpoint = {

        "epoch": epoch,

        "model_state_dict": model.state_dict(),

        "optimizer_state_dict": optimizer.state_dict(),

        "scheduler_state_dict": scheduler.state_dict(),

        "best_accuracy": best_accuracy

    }

    torch.save(

        checkpoint,

        path

    )

    print(f"\nCheckpoint saved -> {path}")


############################################################

def load_checkpoint(

    model,

    optimizer=None,

    scheduler=None,

    path=None,

    device="cpu"

):

    if path is None or not os.path.exists(path):

        print("\nNo checkpoint found.")

        return (

            model,

            optimizer,

            scheduler,

            0,

            0.0

        )

    checkpoint = torch.load(

        path,

        map_location=device

    )

    model.load_state_dict(

        checkpoint["model_state_dict"]

    )

    if optimizer is not None:

        optimizer.load_state_dict(

            checkpoint["optimizer_state_dict"]

        )

    if (

        scheduler is not None

        and

        "scheduler_state_dict" in checkpoint

    ):

        scheduler.load_state_dict(

            checkpoint["scheduler_state_dict"]

        )

    epoch = checkpoint.get(

        "epoch",

        0

    )

    best_accuracy = checkpoint.get(

        "best_accuracy",

        0.0

    )

    print(f"\nCheckpoint loaded -> {path}")

    return (

        model,

        optimizer,

        scheduler,

        epoch,

        best_accuracy

    )