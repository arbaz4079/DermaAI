
from pathlib import Path

import numpy as np
import onnxruntime as ort
from PIL import Image
from torchvision import transforms

ROOT = Path(__file__).resolve().parent.parent
MODEL_PATH = ROOT / "models" / "dermaai_model.onnx"

CLASS_NAMES = [
    "akiec", "bcc", "bkl", "df", "mel", "nv", "vasc"
]

if not MODEL_PATH.exists():
    raise FileNotFoundError(f"ONNX model not found: {MODEL_PATH}")

session_options = ort.SessionOptions()
session_options.intra_op_num_threads = 1
session_options.inter_op_num_threads = 1

session = ort.InferenceSession(
    str(MODEL_PATH),
    sess_options=session_options,
    providers=["CPUExecutionProvider"]
)

INPUT_NAME = session.get_inputs()[0].name
OUTPUT_NAME = session.get_outputs()[0].name

transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])


def predict_image(image_path):
    with Image.open(image_path) as img:
        image = img.convert("RGB")

    image_tensor = transform(image).unsqueeze(0).numpy()

    outputs = session.run(
        [OUTPUT_NAME],
        {INPUT_NAME: image_tensor}
    )[0]

    logits = outputs[0]
    exp_scores = np.exp(logits - np.max(logits))
    probabilities = exp_scores / exp_scores.sum()

    predicted_index = int(np.argmax(probabilities))

    return {
        "predicted_class": CLASS_NAMES[predicted_index],
        "model_score": round(
            float(probabilities[predicted_index]) * 100, 2
        ),
        "all_scores": {
            name: round(float(prob) * 100, 2)
            for name, prob in zip(CLASS_NAMES, probabilities)
        }
    }
