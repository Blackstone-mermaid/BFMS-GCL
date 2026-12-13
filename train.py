"""
train.py

Training script for BMSL-GCL

Includes

✓ Classification Loss
✓ Adaptive Contrastive Loss
✓ Image SSL Loss
✓ Cosine LR Scheduler
✓ Checkpoint Resume
✓ Best Model Saving
"""

import os

import torch
import torch.optim as optim

from torch.optim.lr_scheduler import CosineAnnealingLR
from tqdm import tqdm

from configs.config import (
    TrainingConfig,
    CheckpointConfig,
)

from data_sets.dataloader import (
    get_train_loader,
    get_valid_loader,
)

from models.gcmacl import GCMACL

from losses.classification_loss import ClassificationLoss

from utils.metrics import calculate_metrics

from utils.checkpoint import (
    save_checkpoint,
    load_checkpoint,
)

from utils.logger import Logger
from utils.seed import set_seed


############################################################
# Train One Epoch
############################################################

def train_one_epoch(
    model,
    dataloader,
    optimizer,
    classification_loss_fn,
    device,
):

    model.train()

    running_total_loss = 0.0
    running_ce_loss = 0.0
    running_acl_loss = 0.0
    running_ssl_loss = 0.0

    all_predictions = []
    all_labels = []

    progress_bar = tqdm(
        dataloader,
        desc="Training",
        leave=False,
    )

    for batch in progress_bar:

        input_ids = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)

        images = batch["image"].to(device)

        image_ssl_1 = batch["ssl_view1"].to(device)
        image_ssl_2 = batch["ssl_view2"].to(device)

        labels = batch["label"].to(device)

        optimizer.zero_grad()

        outputs = model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            images=images,
            image_ssl_1=image_ssl_1,
            image_ssl_2=image_ssl_2,
            labels=labels,
        )

        classification_loss = classification_loss_fn(
            outputs["logits"],
            labels,
        )

        contrastive_loss = outputs["contrastive_loss"]
        ssl_loss = outputs["ssl_loss"]

        total_loss = (
            classification_loss
            + TrainingConfig.CONTRASTIVE_WEIGHT * contrastive_loss
            + TrainingConfig.SSL_WEIGHT * ssl_loss
        )

        total_loss.backward()

        torch.nn.utils.clip_grad_norm_(
            model.parameters(),
            TrainingConfig.GRAD_CLIP,
        )

        optimizer.step()

        running_total_loss += total_loss.item()
        running_ce_loss += classification_loss.item()
        running_acl_loss += contrastive_loss.item()
        running_ssl_loss += ssl_loss.item()

        predictions = torch.argmax(outputs["logits"], dim=1)

        all_predictions.extend(
            predictions.detach().cpu().numpy()
        )

        all_labels.extend(
            labels.detach().cpu().numpy()
        )

        progress_bar.set_postfix({
            "Loss": f"{total_loss.item():.4f}",
            "CE": f"{classification_loss.item():.4f}",
            "ACL": f"{contrastive_loss.item():.4f}",
            "SSL": f"{ssl_loss.item():.4f}",
        })

    metrics = calculate_metrics(
        all_labels,
        all_predictions,
    )

    metrics["loss"] = running_total_loss / len(dataloader)
    metrics["classification_loss"] = running_ce_loss / len(dataloader)
    metrics["contrastive_loss"] = running_acl_loss / len(dataloader)
    metrics["ssl_loss"] = running_ssl_loss / len(dataloader)

    return metrics
############################################################
# Validation
############################################################

def validate(
    model,
    dataloader,
    classification_loss_fn,
    device,
):

    ########################################################
    # Evaluation Mode
    ########################################################

    model.eval()

    ########################################################
    # Running Statistics
    ########################################################

    running_loss = 0.0

    all_predictions = []
    all_labels = []

    ########################################################
    # Disable Gradient Computation
    ########################################################

    with torch.no_grad():

        progress_bar = tqdm(
            dataloader,
            desc="Validation",
            leave=False,
        )

        ####################################################
        # Batch Loop
        ####################################################

        for batch in progress_bar:

            ################################################
            # Move Batch to Device
            ################################################

            input_ids = batch["input_ids"].to(device)

            attention_mask = batch["attention_mask"].to(device)

            images = batch["image"].to(device)

            labels = batch["label"].to(device)

            ################################################
            # Forward Pass
            ################################################

            outputs = model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                images=images,
                image_ssl_1=None,
                image_ssl_2=None,
                labels=None,
            )

            ################################################
            # Classification Loss
            ################################################

            classification_loss = classification_loss_fn(
                outputs["logits"],
                labels,
            )

            ################################################
            # Running Loss
            ################################################

            running_loss += classification_loss.item()

            ################################################
            # Predictions
            ################################################

            predictions = torch.argmax(
                outputs["logits"],
                dim=1,
            )

            all_predictions.extend(
                predictions.detach().cpu().numpy()
            )

            all_labels.extend(
                labels.detach().cpu().numpy()
            )

            ################################################
            # Progress Bar
            ################################################

            progress_bar.set_postfix(
                {
                    "Loss": f"{classification_loss.item():.4f}"
                }
            )

    ########################################################
    # Compute Metrics
    ########################################################

    metrics = calculate_metrics(
        all_labels,
        all_predictions,
    )

    ########################################################
    # Average Validation Loss
    ########################################################

    metrics["loss"] = running_loss / len(dataloader)

    ########################################################
    # Return Metrics
    ########################################################

    return metrics
############################################################
# Train
############################################################

def train():

    ########################################################
    # Random Seed
    ########################################################

    set_seed(TrainingConfig.SEED)

    ########################################################
    # Device
    ########################################################

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print(f"\nUsing Device : {device}")

    ########################################################
    # Data Loaders
    ########################################################

    print("\nLoading datasets...")

    train_loader = get_train_loader()
    valid_loader = get_valid_loader()

    print(f"Training batches   : {len(train_loader)}")
    print(f"Validation batches : {len(valid_loader)}")

    ########################################################
    # Model
    ########################################################

    print("\nBuilding model...")

    model = GCMACL().to(device)

    ########################################################
    # Loss
    ########################################################

    classification_loss_fn = ClassificationLoss().to(device)

    ########################################################
    # Optimizer
    ########################################################

    optimizer = optim.AdamW(

        filter(
            lambda p: p.requires_grad,
            model.parameters()
        ),

        lr=TrainingConfig.LEARNING_RATE,

        weight_decay=TrainingConfig.WEIGHT_DECAY,

    )

    ########################################################
    # Scheduler
    ########################################################

    scheduler = CosineAnnealingLR(

        optimizer,

        T_max=TrainingConfig.EPOCHS,

    )

    ########################################################
    # Logger
    ########################################################

    logger = Logger()

    ########################################################
    # Resume Variables
    ########################################################

    best_accuracy = 0.0
    start_epoch = 0

    last_checkpoint = os.path.join(

        CheckpointConfig.SAVE_DIR,

        CheckpointConfig.LAST_MODEL,

    )

    ########################################################
    # Resume Training
    ########################################################

    if (

        TrainingConfig.RESUME_TRAINING

        and

        os.path.exists(last_checkpoint)

    ):

        print("\nResuming Previous Checkpoint...\n")

        (

            model,

            optimizer,

            scheduler,

            start_epoch,

            best_accuracy,

        ) = load_checkpoint(

            model=model,

            optimizer=optimizer,

            scheduler=scheduler,

            path=last_checkpoint,

            device=device,

        )

        print(f"Start Epoch   : {start_epoch}")
        print(f"Best Accuracy : {best_accuracy:.4f}")

    ########################################################
    # Start Training
    ########################################################

    print("\n" + "=" * 60)
    print("Training Started")
    print("=" * 60)

    ########################################################
    # Epoch Loop
    ########################################################

    for epoch in range(start_epoch, TrainingConfig.EPOCHS):

        print("\n" + "-" * 60)
        print(f"Epoch {epoch + 1}/{TrainingConfig.EPOCHS}")
        print("-" * 60)

        ####################################################
        # Train
        ####################################################

        train_metrics = train_one_epoch(

            model=model,

            dataloader=train_loader,

            optimizer=optimizer,

            classification_loss_fn=classification_loss_fn,

            device=device,

        )

        ####################################################
        # Validation
        ####################################################

        valid_metrics = validate(

            model=model,

            dataloader=valid_loader,

            classification_loss_fn=classification_loss_fn,

            device=device,

        )

        ####################################################
        # Scheduler
        ####################################################

        scheduler.step()

        current_lr = optimizer.param_groups[0]["lr"]

        ####################################################
        # Print Results
        ####################################################

        print("\nTraining Results")

        print(f"Total Loss          : {train_metrics['loss']:.4f}")
        print(f"Classification Loss : {train_metrics['classification_loss']:.4f}")
        print(f"Contrastive Loss    : {train_metrics['contrastive_loss']:.4f}")
        print(f"SSL Loss            : {train_metrics['ssl_loss']:.4f}")

        print(f"Accuracy            : {train_metrics['accuracy']:.4f}")
        print(f"Precision           : {train_metrics['precision']:.4f}")
        print(f"Recall              : {train_metrics['recall']:.4f}")
        print(f"F1 Score            : {train_metrics['f1']:.4f}")

        print(f"Learning Rate       : {current_lr:.8f}")

        print("\nValidation Results")

        print(f"Loss                : {valid_metrics['loss']:.4f}")
        print(f"Accuracy            : {valid_metrics['accuracy']:.4f}")
        print(f"Precision           : {valid_metrics['precision']:.4f}")
        print(f"Recall              : {valid_metrics['recall']:.4f}")
        print(f"F1 Score            : {valid_metrics['f1']:.4f}")

        ####################################################
        # Save Best Model
        ####################################################

        if valid_metrics["accuracy"] > best_accuracy:

            best_accuracy = valid_metrics["accuracy"]

            save_checkpoint(

                model=model,

                optimizer=optimizer,

                scheduler=scheduler,

                epoch=epoch + 1,

                path=os.path.join(

                    CheckpointConfig.SAVE_DIR,

                    CheckpointConfig.BEST_MODEL,

                ),

                best_accuracy=best_accuracy,

            )

            print("\n✓ Best Model Saved")

        ####################################################
        # Save Last Checkpoint
        ####################################################

        save_checkpoint(

            model=model,

            optimizer=optimizer,

            scheduler=scheduler,

            epoch=epoch + 1,

            path=os.path.join(

                CheckpointConfig.SAVE_DIR,

                CheckpointConfig.LAST_MODEL,

            ),

            best_accuracy=best_accuracy,

        )

        ####################################################
        # Logger
        ####################################################

        logger.log(

            epoch=epoch + 1,

            train_loss=train_metrics["loss"],

            train_accuracy=train_metrics["accuracy"],

            validation_loss=valid_metrics["loss"],

            validation_accuracy=valid_metrics["accuracy"],

        )

    ########################################################
    # Save Final Model
    ########################################################

    final_model_path = os.path.join(

        CheckpointConfig.SAVE_DIR,

        CheckpointConfig.FINAL_MODEL,

    )

    torch.save(

        model.state_dict(),

        final_model_path,

    )

    print("\n" + "=" * 60)
    print("Training Finished Successfully!")
    print(f"Final Model Saved : {final_model_path}")
    print(f"Best Validation Accuracy : {best_accuracy:.4f}")
    print("=" * 60)


############################################################
# Main
############################################################

if __name__ == "__main__":

    train()