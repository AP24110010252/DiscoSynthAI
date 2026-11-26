"""
================================================================================
DISCOSYNTH AI - FLASK BACKEND API
================================================================================

DESCRIPTION:
    DiscoSynth AI backend is a Flask REST API that powers the legal
    intelligence frontend. It loads a trained Random Forest classifier
    (serialized by backend/model.py) and exposes endpoints for:

      * Single document classification
      * Synthetic legal metadata generation
      * Batch CSV classification
      * Analytics dashboard data
      * Generative AI image generation (Stability AI)
      * File downloads for generated results

ARCHITECTURE:
    Flask application with CORS enabled. The trained model is loaded once at
    startup from models/DiscoSynth_AI_Model.pkl. All prediction endpoints use
    this in-memory model object.

ENDPOINTS:
    GET  /                         - Serves the frontend index.html
    GET  /<path:filename>          - Serves static frontend assets
    GET  /api/health               - Health check + active model list
    POST /api/generate             - Generate synthetic data + classify it
    POST /api/classify             - Classify a single document
    GET  /api/analytics            - Aggregated classification statistics
    POST /api/batch                - Classify an uploaded CSV in batch
    POST /api/generate-image       - Generate an image via Stability AI
    GET  /api/generated-image/<f>  - Serve a generated image file
    GET  /api/download/<filename>  - Download a generated CSV file

INPUT FEATURES (6):
    Document_Type, Confidentiality, Keywords, File_Size_KB, Case_Related,
    Privilege_Flag

ENVIRONMENT VARIABLES (.env):
    STABILITY_API_KEY   - Required for /api/generate-image (optional overall)

RUN:
    python3 app.py      (starts on http://127.0.0.1:5000)

PREREQUISITE:
    Run backend/model.py first to create models/DiscoSynth_AI_Model.pkl
"""

import os
import uuid
import joblib
import pandas as pd
import requests

from pathlib import Path
from dotenv import load_dotenv

from flask import (
    Flask,
    request,
    jsonify,
    send_file,
    send_from_directory
)

from flask_cors import CORS
from werkzeug.utils import secure_filename

from data_generator import generate_synthetic_data


# =====================================
# 1. APPLICATION CONFIGURATION
# =====================================
# Paths are resolved relative to this file so the app runs from any CWD.
# FRONTEND_DIR points to the sibling frontend/ directory served by Flask.

BASE_DIR = Path(__file__).resolve().parent
PROJECT_DIR = BASE_DIR.parent
FRONTEND_DIR = PROJECT_DIR / "frontend"

# Path to the serialized Random Forest pipeline produced by model.py
MODEL_PATH = BASE_DIR / "models" / "DiscoSynth_AI_Model.pkl"

# Directory for generated CSV results and metrics
OUTPUT_DIR = BASE_DIR / "outputs"

OUTPUT_DIR.mkdir(exist_ok=True)

# Load environment variables from backend/.env (never committed to git)
load_dotenv(BASE_DIR / ".env")

# Stability AI key for the generative image endpoint
STABILITY_API_KEY = os.getenv("STABILITY_API_KEY")

# Flask app with CORS so the browser-based frontend can call it
app = Flask(__name__)
CORS(app)

# Cap upload size at 10 MB to prevent abuse
app.config["MAX_CONTENT_LENGTH"] = 10 * 1024 * 1024

# The six features the classifier expects (must match model.py)
FEATURES = [
    "Document_Type",
    "Confidentiality",
    "Keywords",
    "File_Size_KB",
    "Case_Related",
    "Privilege_Flag"
]

# Allowed document type values (validated on classify / batch)
DOCUMENT_TYPES = [
    "Contract",
    "Email",
    "Court Filing",
    "Financial Record",
    "Legal Notice",
    "Evidence"
]


# Load trained Random Forest model at startup.
# If the pickle is missing, fail fast with a clear message telling the
# operator to run model.py first.
if not MODEL_PATH.exists():
    raise FileNotFoundError(
        "AI model not found. Run python3 model.py first."
    )

model = joblib.load(MODEL_PATH)

print("DiscoSynth AI backend started!")
print("Random Forest model loaded successfully!")

if STABILITY_API_KEY:
    print("Stability AI API key loaded successfully!")
else:
    print("Warning: Stability AI API key not configured.")


# =====================================
# 2. HOME PAGE
# =====================================

@app.route("/")
def home():
    return send_from_directory(
        FRONTEND_DIR,
        "index.html"
    )


@app.route("/<path:filename>")
def frontend_files(filename):
    return send_from_directory(
        FRONTEND_DIR,
        filename
    )


# =====================================
# 3. HEALTH CHECK
# =====================================

@app.route("/api/health", methods=["GET"])
def health():
    """
    Health check endpoint.
    Returns backend status and the list of active AI models.
    Used by the frontend to confirm the server is reachable.
    """

    return jsonify({
        "status": "success",
        "message": "DiscoSynth AI backend is running",
        "models": [
            "Random Forest Classifier",
            "Stability AI Stable Image Core"
        ]
    })


# =====================================
# 4. SYNTHETIC DATA GENERATOR
# =====================================

@app.route("/api/generate", methods=["POST"])
def generate_data():
    """
    Generate synthetic legal metadata and classify each record.

    Request body (JSON): { "number": <int 10-1000> }
    Response: summary counts, first 20 records, and a download URL for the
    full CSV written to outputs/.
    """

    try:
        data = request.get_json(silent=True) or {}

        number = int(data.get("number", 100))

        if number < 10 or number > 1000:
            return jsonify({
                "status": "error",
                "message": "Generate between 10 and 1000 records."
            }), 400

        generated = generate_synthetic_data(number)

        features = generated[FEATURES].copy()

        generated["Classification"] = model.predict(features)

        relevant = int(
            (generated["Classification"] == "Relevant").sum()
        )

        not_relevant = int(
            (generated["Classification"] == "Not Relevant").sum()
        )

        filename = f"generated_{uuid.uuid4().hex[:8]}.csv"
        file_path = OUTPUT_DIR / filename

        generated.to_csv(file_path, index=False)

        return jsonify({
            "status": "success",
            "message": "Synthetic data generated successfully!",
            "total_records": len(generated),
            "relevant": relevant,
            "not_relevant": not_relevant,
            "records": generated.head(20).fillna("").to_dict(
                orient="records"
            ),
            "download_url": f"/api/download/{filename}"
        })

    except Exception as e:

        return jsonify({
            "status": "error",
            "message": str(e)
        }), 500


# =====================================
# 5. SINGLE DOCUMENT CLASSIFICATION
# =====================================

@app.route("/api/classify", methods=["POST"])
def classify_document():
    """
    Classify a single legal document.

    Request body (JSON) must contain all six FEATURES.
    Validates Document_Type and Confidentiality against allowed values,
    and File_Size_KB within [1, 100000].
    Returns the predicted class (Relevant / Not Relevant) and confidence.
    """

    try:
        data = request.get_json(silent=True) or {}

        missing = [
            field for field in FEATURES
            if field not in data
        ]

        if missing:
            return jsonify({
                "status": "error",
                "message": "Missing fields: " + ", ".join(missing)
            }), 400

        if data["Document_Type"] not in DOCUMENT_TYPES:
            return jsonify({
                "status": "error",
                "message": "Invalid document type."
            }), 400

        if data["Confidentiality"] not in [
            "Low", "Medium", "High"
        ]:
            return jsonify({
                "status": "error",
                "message": "Invalid confidentiality level."
            }), 400

        file_size = float(data["File_Size_KB"])

        if not 1 <= file_size <= 100000:
            return jsonify({
                "status": "error",
                "message": "File size must be between 1 and 100000 KB."
            }), 400

        sample = pd.DataFrame([{
            "Document_Type": data["Document_Type"],
            "Confidentiality": data["Confidentiality"],
            "Keywords": str(data["Keywords"]),
            "File_Size_KB": file_size,
            "Case_Related": bool(data["Case_Related"]),
            "Privilege_Flag": bool(data["Privilege_Flag"])
        }])

        prediction = model.predict(sample)[0]
        probabilities = model.predict_proba(sample)[0]

        confidence = float(max(probabilities) * 100)

        return jsonify({
            "status": "success",
            "prediction": str(prediction),
            "confidence": round(confidence, 2),
            "message": "Document classified successfully!"
        })

    except (ValueError, TypeError) as e:

        return jsonify({
            "status": "error",
            "message": str(e)
        }), 400

    except Exception as e:

        return jsonify({
            "status": "error",
            "message": str(e)
        }), 500


# =====================================
# 6. ANALYTICS DASHBOARD
# =====================================

@app.route("/api/analytics", methods=["GET"])
def analytics():
    """
    Aggregated classification statistics for the analytics dashboard.

    Generates 1000 synthetic records, classifies them with the model, and
    returns counts by classification and by document type.
    """

    try:
        df = generate_synthetic_data(1000)

        features = df[FEATURES].copy()
        predictions = model.predict(features)

        df["Classification"] = predictions

        classification_counts = (
            df["Classification"].value_counts().to_dict()
        )

        document_counts = (
            df["Document_Type"].value_counts().to_dict()
        )

        return jsonify({
            "status": "success",
            "total_records": len(df),
            "classification": classification_counts,
            "document_types": document_counts
        })

    except Exception as e:

        return jsonify({
            "status": "error",
            "message": str(e)
        }), 500


# =====================================
# 7. BATCH CSV CLASSIFICATION
# =====================================

@app.route("/api/batch", methods=["POST"])
def batch_classification():
    """
    Batch classify an uploaded CSV file.

    Multipart form upload with key "file". The CSV must contain all six
    FEATURES as columns. Up to 10,000 records are supported. Each row is
    classified and the results (with a Predicted_Classification column) are
    written to outputs/ and offered for download.
    """

    try:
        if "file" not in request.files:
            return jsonify({
                "status": "error",
                "message": "Please upload a CSV file."
            }), 400

        file = request.files["file"]

        if not file.filename.lower().endswith(".csv"):
            return jsonify({
                "status": "error",
                "message": "Only CSV files are supported."
            }), 400

        df = pd.read_csv(file)

        if df.empty:
            return jsonify({
                "status": "error",
                "message": "The uploaded CSV is empty."
            }), 400

        if len(df) > 10000:
            return jsonify({
                "status": "error",
                "message": "Maximum 10000 records allowed."
            }), 400

        missing = [
            column for column in FEATURES
            if column not in df.columns
        ]

        if missing:
            return jsonify({
                "status": "error",
                "message": "Missing columns: " + ", ".join(missing)
            }), 400

        input_data = df[FEATURES].copy()

        if input_data.isnull().any().any():
            return jsonify({
                "status": "error",
                "message": "CSV contains missing feature values."
            }), 400

        predictions = model.predict(input_data)

        df["Predicted_Classification"] = predictions

        filename = f"batch_{uuid.uuid4().hex[:8]}.csv"
        file_path = OUTPUT_DIR / filename

        df.to_csv(file_path, index=False)

        relevant = int(
            (predictions == "Relevant").sum()
        )

        not_relevant = int(
            (predictions == "Not Relevant").sum()
        )

        return jsonify({
            "status": "success",
            "message": "Batch classification completed!",
            "total_records": len(df),
            "relevant": relevant,
            "not_relevant": not_relevant,
            "records": df.head(20).fillna("").to_dict(
                orient="records"
            ),
            "download_url": f"/api/download/{filename}"
        })

    except Exception as e:

        return jsonify({
            "status": "error",
            "message": str(e)
        }), 500


# =====================================
# 8. GENERATIVE AI - STABILITY AI
# =====================================

@app.route("/api/generate-image", methods=["POST"])
def generate_image():
    """
    Generate an AI image from a text prompt using Stability AI.

    Requires STABILITY_API_KEY in backend/.env.
    Request body (JSON): { "prompt": "<text description>" }
    Saves the returned PNG to outputs/ and provides a URL to view/download it.
    """

    try:
        if not STABILITY_API_KEY:
            return jsonify({
                "status": "error",
                "message": "Stability AI API key is not configured."
            }), 500

        data = request.get_json(silent=True) or {}

        prompt = str(data.get("prompt", "")).strip()

        if not prompt:
            return jsonify({
                "status": "error",
                "message": "Please enter an image prompt."
            }), 400

        if len(prompt) > 2000:
            return jsonify({
                "status": "error",
                "message": "Prompt must be under 2000 characters."
            }), 400

        response = requests.post(
            "https://api.stability.ai/v2beta/stable-image/generate/core",

            headers={
                "Authorization": f"Bearer {STABILITY_API_KEY}",
                "Accept": "image/*"
            },

            files={
                "none": (None, "")
            },

            data={
                "prompt": prompt,
                "output_format": "png"
            },

            timeout=120
        )

        if response.status_code != 200:
            return jsonify({
                "status": "error",
                "message": "Stability AI error: " + response.text[:1000]
            }), response.status_code

        if not response.headers.get(
            "Content-Type", ""
        ).startswith("image/"):

            return jsonify({
                "status": "error",
                "message": "The AI did not return a valid image."
            }), 502

        filename = f"ai_image_{uuid.uuid4().hex[:10]}.png"

        image_path = OUTPUT_DIR / filename

        with open(image_path, "wb") as image_file:
            image_file.write(response.content)

        return jsonify({
            "status": "success",
            "message": "Image generated successfully!",
            "image_url": f"/api/generated-image/{filename}",
            "filename": filename
        })

    except requests.RequestException as e:

        return jsonify({
            "status": "error",
            "message": f"Stability AI connection failed: {str(e)}"
        }), 502

    except Exception as e:

        return jsonify({
            "status": "error",
            "message": str(e)
        }), 500


# =====================================
# 9. VIEW GENERATED IMAGES
# =====================================

@app.route("/api/generated-image/<filename>", methods=["GET"])
def view_generated_image(filename):
    """
    Serve a previously generated AI image by filename.

    Only files prefixed with "ai_image_" are allowed (path traversal guard).
    Returns the PNG with the correct mimetype, or 404 if missing.
    """

    safe_name = secure_filename(filename)

    if not safe_name.startswith("ai_image_"):
        return jsonify({
            "status": "error",
            "message": "Invalid image filename."
        }), 400

    image_path = OUTPUT_DIR / safe_name

    if not image_path.is_file():
        return jsonify({
            "status": "error",
            "message": "Image not found."
        }), 404

    return send_file(
        image_path,
        mimetype="image/png"
    )


# =====================================
# 10. DOWNLOAD CSV RESULTS
# =====================================

@app.route("/api/download/<filename>", methods=["GET"])
def download_file(filename):
    """
    Download a generated CSV result file (e.g. from /api/generate or /api/batch).

    Only files ending in ".csv" are served, from outputs/. Returns 404 if the
    file does not exist or the name is unsafe.
    """

    safe_name = secure_filename(filename)
    file_path = OUTPUT_DIR / safe_name

    if not file_path.is_file() or not safe_name.endswith(".csv"):
        return jsonify({
            "status": "error",
            "message": "File not found."
        }), 404

    return send_file(
        file_path,
        as_attachment=True,
        download_name=safe_name
    )


# =====================================
# 11. RUN FLASK SERVER
# =====================================
# Entry point: starts the Flask development server on port 5000.
# In production, serve this app with gunicorn instead (see requirements.txt).

if __name__ == "__main__":

    app.run(
        host="127.0.0.1",
        port=5000,
        debug=True
    )
