import os
import tempfile
from pathlib import Path

from flask import Flask, jsonify, render_template, request
from werkzeug.utils import secure_filename

from car_classifier_detector import CarClassifier

BASE_DIR = Path(__file__).resolve().parent
DEFAULT_MODEL_PATH = BASE_DIR / "models" / "car_classifier_best.pth"
MODEL_PATH = Path(os.environ.get("AI_REAL_MODEL_PATH", str(DEFAULT_MODEL_PATH)))
ALLOWED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".gif", ".webp"}

app = Flask(__name__)
_detector = None


def get_detector() -> CarClassifier:
    global _detector
    if _detector is None:
        _detector = CarClassifier(str(MODEL_PATH))
    return _detector


def is_allowed_file(filename: str) -> bool:
    return Path(filename).suffix.lower() in ALLOWED_EXTENSIONS


@app.get("/")
def index():
    return render_template("index.html", model_path=str(MODEL_PATH))


@app.get("/health")
def health():
    return jsonify(
        {
            "status": "ok",
            "model_exists": MODEL_PATH.exists(),
            "model_path": str(MODEL_PATH),
        }
    )


@app.post("/predict")
def predict():
    if "image" not in request.files:
        return jsonify({"error": "No file uploaded. Use form field name: image"}), 400

    image_file = request.files["image"]
    if not image_file.filename:
        return jsonify({"error": "Empty filename"}), 400

    safe_name = secure_filename(image_file.filename)
    if not is_allowed_file(safe_name):
        return jsonify({"error": "Unsupported format. Use JPG, PNG, BMP, GIF, or WebP."}), 400

    suffix = Path(safe_name).suffix.lower() or ".jpg"
    temp_path = None

    try:
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
            image_file.save(tmp.name)
            temp_path = tmp.name

        classification, confidence = get_detector().predict(temp_path, return_confidence=True)

        return jsonify(
            {
                "filename": safe_name,
                "classification": classification,
                "confidence": round(float(confidence), 6),
                "is_real": classification == "real",
                "is_fake": classification == "fake",
            }
        )
    except FileNotFoundError as exc:
        return jsonify({"error": str(exc)}), 500
    except ValueError as exc:
        return jsonify({"error": str(exc)}), 400
    except Exception as exc:
        return jsonify({"error": f"Prediction failed: {exc}"}), 500
    finally:
        if temp_path and os.path.exists(temp_path):
            os.remove(temp_path)


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=True)
