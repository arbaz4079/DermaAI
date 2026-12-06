
import csv
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.optim import Adam

from preprocessing.data_loader import (
    build_loaders,
    CLASS_NAMES,
    CLASS_TO_IDX
)

from training.cnn_model import create_cnn_model


# ==========================================
# CONFIGURATION
# ==========================================

ROOT = Path(__file__).resolve().parent.parent

MODEL_DIR = ROOT / "models"
REPORT_DIR = ROOT / "reports"

BEST_MODEL_PATH = MODEL_DIR / "best_skin_cancer_cnn.pth"
HISTORY_PATH = REPORT_DIR / "training_history.csv"

EPOCHS = 10
LEARNING_RATE = 0.001
WEIGHT_DECAY = 0.0001
PATIENCE = 3

DEVICE = torch.device("cpu")


# ==========================================
# REPRODUCIBILITY
# ==========================================

def set_seed(seed=42):

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


# ==========================================
# CLASS WEIGHTS
# ==========================================

def calculate_class_weights(train_loader):

    counts = torch.zeros(len(CLASS_NAMES))

    for row in train_loader.dataset.rows:
        class_index = CLASS_TO_IDX[row["dx"]]
        counts[class_index] += 1

    if torch.any(counts == 0):
        raise ValueError("A training class has zero images.")

    total = counts.sum()

    weights = total / (len(CLASS_NAMES) * counts)

    print("\nClass weights:")

    for name, weight in zip(CLASS_NAMES, weights):
        print(f"{name}: {weight.item():.4f}")

    return weights.to(DEVICE)


# ==========================================
# TRAINING FUNCTION
# ==========================================

def train_one_epoch(model, loader, criterion, optimizer):

    model.train()

    total_loss = 0.0
    correct = 0
    total = 0

    for images, labels in loader:

        images = images.to(DEVICE)
        labels = labels.to(DEVICE)

        optimizer.zero_grad()

        outputs = model(images)
        loss = criterion(outputs, labels)

        loss.backward()
        optimizer.step()

        batch_size = labels.size(0)

        total_loss += loss.item() * batch_size

        predictions = outputs.argmax(dim=1)

        correct += (predictions == labels).sum().item()
        total += batch_size

    return total_loss / total, correct / total


# ==========================================
# VALIDATION FUNCTION
# ==========================================

def validate(model, loader, criterion):

    model.eval()

    total_loss = 0.0
    correct = 0
    total = 0

    with torch.no_grad():

        for images, labels in loader:

            images = images.to(DEVICE)
            labels = labels.to(DEVICE)

            outputs = model(images)

            loss = criterion(outputs, labels)

            batch_size = labels.size(0)

            total_loss += loss.item() * batch_size

            predictions = outputs.argmax(dim=1)

            correct += (predictions == labels).sum().item()
            total += batch_size

    return total_loss / total, correct / total


# ==========================================
# SAVE TRAINING HISTORY
# ==========================================

def save_history(history):

    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    with HISTORY_PATH.open(
        "w",
        newline="",
        encoding="utf-8"
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=[
                "epoch",
                "train_loss",
                "train_accuracy",
                "val_loss",
                "val_accuracy"
            ]
        )

        writer.writeheader()
        writer.writerows(history)


# ==========================================
# MAIN TRAINING PIPELINE
# ==========================================

def main():

    set_seed()

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    print("=" * 50)
    print("SKIN CANCER CNN TRAINING")
    print("=" * 50)

    print("Device:", DEVICE)
    print("Maximum epochs:", EPOCHS)

    # Load datasets
    train_loader, val_loader, test_loader = build_loaders()

    print("\nTraining images:", len(train_loader.dataset))
    print("Validation images:", len(val_loader.dataset))
    print("Test images:", len(test_loader.dataset))

    # Initialize CNN
    model = create_cnn_model(
        num_classes=len(CLASS_NAMES)
    ).to(DEVICE)

    # Calculate class weights
    class_weights = calculate_class_weights(train_loader)

    # Weighted loss
    criterion = nn.CrossEntropyLoss(
        weight=class_weights
    )

    # Optimizer
    optimizer = Adam(
        model.parameters(),
        lr=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY
    )

    best_val_loss = float("inf")
    epochs_without_improvement = 0

    history = []

    # ======================================
    # EPOCH LOOP
    # ======================================

    for epoch in range(1, EPOCHS + 1):

        print(f"\nEpoch {epoch}/{EPOCHS}")
        print("-" * 40)

        train_loss, train_accuracy = train_one_epoch(
            model,
            train_loader,
            criterion,
            optimizer
        )

        val_loss, val_accuracy = validate(
            model,
            val_loader,
            criterion
        )

        print(f"Train Loss: {train_loss:.4f}")
        print(f"Train Accuracy: {train_accuracy * 100:.2f}%")

        print(f"Validation Loss: {val_loss:.4f}")
        print(f"Validation Accuracy: {val_accuracy * 100:.2f}%")

        history.append({
            "epoch": epoch,
            "train_loss": train_loss,
            "train_accuracy": train_accuracy,
            "val_loss": val_loss,
            "val_accuracy": val_accuracy
        })

        save_history(history)

        # Save best model using validation loss
        if val_loss < best_val_loss:

            best_val_loss = val_loss
            epochs_without_improvement = 0

            torch.save({
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "class_names": CLASS_NAMES,
                "class_weights": class_weights.cpu(),
                "image_size": 224,
                "val_loss": val_loss,
                "val_accuracy": val_accuracy
            }, BEST_MODEL_PATH)

            print("Best model checkpoint saved!")

        else:

            epochs_without_improvement += 1

            print(
                "No validation loss improvement:",
                epochs_without_improvement,
                "/",
                PATIENCE
            )

        # Early stopping
        if epochs_without_improvement >= PATIENCE:

            print("\nEarly stopping triggered.")
            break

    print("\n" + "=" * 50)
    print("CNN TRAINING FINISHED")
    print("=" * 50)

    print("Best validation loss:", round(best_val_loss, 4))
    print("Best model:", BEST_MODEL_PATH)
    print("Training history:", HISTORY_PATH)

    print("\nTest dataset has not been used.")
    print("We will evaluate it separately after training.")


if __name__ == "__main__":
    main()
