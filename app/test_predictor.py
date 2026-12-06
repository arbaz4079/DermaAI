
from pathlib import Path

from app.predictor import predict_image

ROOT = Path(__file__).resolve().parent.parent

IMAGE_DIR = ROOT / "data" / "downloaded" / "images"

# Find one available dataset image
image_files = list(IMAGE_DIR.rglob("*.jpg"))

if not image_files:
    raise FileNotFoundError("No JPG images found in dataset.")

test_image = image_files[0]

print("CNN PREDICTION TEST")
print("=" * 40)
print("Image:", test_image.name)

result = predict_image(test_image)

print("\nPrediction successful!")
print("Predicted class:", result["predicted_class"])
print("Model score:", result["model_score"], "%")

print("\nAll class scores:")

for class_name, score in result["all_scores"].items():
    print(f"{class_name}: {score}%")
