
import base64
import csv
import uuid
from pathlib import Path

from flask import Flask, render_template, request
from werkzeug.utils import secure_filename

from app.predictor import predict_image


ROOT = Path(__file__).resolve().parent.parent
UPLOAD_FOLDER = ROOT / "uploads"
HISTORY_FILE = ROOT / "reports" / "training_history.csv"

ALLOWED_EXTENSIONS = {"jpg", "jpeg", "png"}
MAX_FILE_SIZE = 5 * 1024 * 1024  # 5 MB

app = Flask(__name__)

app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER
app.config["MAX_CONTENT_LENGTH"] = MAX_FILE_SIZE

UPLOAD_FOLDER.mkdir(parents=True, exist_ok=True)


def allowed_file(filename):
    return (
        "." in filename
        and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS
    )


# Home Page
@app.route("/", methods=["GET"])
def home():
    return render_template("index.html")


# Model Performance Dashboard
@app.route("/performance", methods=["GET"])
def performance():

    training_history = []

    if HISTORY_FILE.exists():
        try:
            with open(
                HISTORY_FILE,
                "r",
                newline="",
                encoding="utf-8"
            ) as csvfile:

                reader = csv.DictReader(csvfile)

                for row in reader:
                    training_history.append({
                        "epoch": int(row["epoch"]),
                        "train_accuracy": float(row["train_accuracy"]) * 100,
                        "val_accuracy": float(row["val_accuracy"]) * 100
                    })

        except (ValueError, KeyError, OSError):
            app.logger.exception("Unable to read training history")

    return render_template(
        "performance.html",
        training_history=training_history
    )


# Skin Lesion Image Prediction
@app.route("/predict", methods=["POST"])
def predict():

    if "image" not in request.files:
        return render_template(
            "index.html",
            error="Please select an image."
        )

    file = request.files["image"]

    if file.filename == "":
        return render_template(
            "index.html",
            error="No image selected."
        )

    if not allowed_file(file.filename):
        return render_template(
            "index.html",
            error="Only JPG, JPEG and PNG images are allowed."
        )

    original_filename = secure_filename(file.filename)

    if not original_filename:
        return render_template(
            "index.html",
            error="Invalid image filename."
        )

    filename = f"{uuid.uuid4().hex}_{original_filename}"
    image_path = UPLOAD_FOLDER / filename

    try:
        file.save(image_path)

        # Generate prediction
        result = predict_image(image_path)

        # Convert uploaded image to Base64 for display
        image_bytes = image_path.read_bytes()
        encoded_image = base64.b64encode(image_bytes).decode("ascii")

        extension = original_filename.rsplit(".", 1)[1].lower()

        if extension in {"jpg", "jpeg"}:
            mime_type = "image/jpeg"
        else:
            mime_type = "image/png"

        uploaded_image = (
            f"data:{mime_type};base64,{encoded_image}"
        )

        return render_template(
            "result.html",
            result=result,
            uploaded_image=uploaded_image
        )

    except Exception:
        app.logger.exception("Prediction failed")

        return render_template(
            "index.html",
            error="Unable to process this image. Please try another image."
        )

    finally:
        if image_path.exists():
            image_path.unlink()


# File Size Error Handler
@app.errorhandler(413)
def file_too_large(error):
    return render_template(
        "index.html",
        error="Image size must not exceed 5 MB."
    ), 413


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=False)
