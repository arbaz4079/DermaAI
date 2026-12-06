
from pathlib import Path
import csv
import torch

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
)

from preprocessing.data_loader import build_loaders, CLASS_NAMES
from training.cnn_model import create_cnn_model


ROOT = Path(__file__).resolve().parent.parent
MODEL_PATH = ROOT / "models" / "best_skin_cancer_cnn.pth"
REPORT_DIR = ROOT / "reports"

DEVICE = torch.device("cpu")


def main():
    print("SKIN CANCER CNN TEST EVALUATION")
    print("=" * 45)

    # Load test dataset
    _, _, test_loader = build_loaders()
    print(f"Test images: {len(test_loader.dataset)}")

    # Load best saved model
    checkpoint = torch.load(
        MODEL_PATH,
        map_location=DEVICE,
        weights_only=False
    )

    model = create_cnn_model(num_classes=len(CLASS_NAMES))
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(DEVICE)
    model.eval()

    y_true = []
    y_pred = []

    print("\nEvaluating test images...")

    with torch.no_grad():
        for images, labels in test_loader:
            outputs = model(images.to(DEVICE))
            predictions = torch.argmax(outputs, dim=1)

            y_true.extend(labels.cpu().tolist())
            y_pred.extend(predictions.cpu().tolist())

    # Calculate evaluation metrics
    accuracy = accuracy_score(y_true, y_pred)

    report = classification_report(
        y_true,
        y_pred,
        labels=list(range(len(CLASS_NAMES))),
        target_names=CLASS_NAMES,
        digits=4,
        zero_division=0
    )

    matrix = confusion_matrix(
        y_true,
        y_pred,
        labels=list(range(len(CLASS_NAMES)))
    )

    print("\nTEST ACCURACY")
    print(f"{accuracy * 100:.2f}%")

    print("\nCLASSIFICATION REPORT")
    print(report)

    print("\nCONFUSION MATRIX")
    print(matrix)

    # Save evaluation report
    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    with open(
        REPORT_DIR / "test_evaluation.txt",
        "w",
        encoding="utf-8"
    ) as file:
        file.write("SKIN CANCER CNN TEST EVALUATION\n")
        file.write(f"Test accuracy: {accuracy * 100:.2f}%\n\n")
        file.write(report)
        file.write("\nConfusion Matrix:\n")
        file.write(str(matrix))

    # Save confusion matrix CSV
    with open(
        REPORT_DIR / "confusion_matrix.csv",
        "w",
        newline="",
        encoding="utf-8"
    ) as file:
        writer = csv.writer(file)
        writer.writerow(["Actual / Predicted"] + CLASS_NAMES)

        for class_name, row in zip(CLASS_NAMES, matrix):
            writer.writerow([class_name] + row.tolist())

    print("\nEvaluation completed!")
    print("Reports saved in the reports folder.")


if __name__ == "__main__":
    main()
