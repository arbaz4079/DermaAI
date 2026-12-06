
from pathlib import Path

import torch
from PIL import Image
from torchvision import transforms

from training.cnn_model import create_cnn_model


ROOT = Path(__file__).resolve().parent.parent
MODEL_PATH = ROOT / "models" / "best_skin_cancer_cnn.pth"

DEVICE = torch.device("cpu")

CLASS_NAMES = [
    "akiec",
    "bcc",
    "bkl",
    "df",
    "mel",
    "nv",
    "vasc",
]

transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])


def load_model():
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Trained model not found: {MODEL_PATH}"
        )

    checkpoint = torch.load(
        MODEL_PATH,
        map_location=DEVICE,
        weights_only=False
    )

    model = create_cnn_model(num_classes=7)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(DEVICE)
    model.eval()

    return model


model = load_model()


def predict_image(image_path):
    with Image.open(image_path) as img:
        image = img.convert("RGB")

    image_tensor = transform(image).unsqueeze(0).to(DEVICE)

    with torch.no_grad():
        outputs = model(image_tensor)
        probabilities = torch.softmax(outputs, dim=1)

    confidence, predicted_index = torch.max(
        probabilities, dim=1
    )

    return {
        "predicted_class": CLASS_NAMES[predicted_index.item()],
        "model_score": round(confidence.item() * 100, 2),
        "all_scores": {
            name: round(prob * 100, 2)
            for name, prob in zip(
                CLASS_NAMES,
                probabilities[0].tolist()
            )
        }
    }
