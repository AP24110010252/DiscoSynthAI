
import os
import uuid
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
from model import GenAIClassifier


# =====================================
# 1. APPLICATION CONFIGURATION
# =====================================

BASE_DIR = Path(__file__).resolve().parent
PROJECT_DIR = BASE_DIR.parent
FRONTEND_DIR = PROJECT_DIR / "frontend"

MODEL_DIR = BASE_DIR / "models"
OUTPUT_DIR = BASE_DIR / "outputs"

OUTPUT_DIR.mkdir(exist_ok=True)
MODEL_DIR.mkdir(exist_ok=True)

# Load environment variables
load_dotenv(BASE_DIR / ".env")

STABILITY_API_KEY = os.getenv("STABILITY_API_KEY")

app = Flask(__name__)
CORS(app)

app.config["MAX_CONTENT_LENGTH"] = 10 * 1024 * 1024

FEATURES = [
    "Document_Type",
    "Confidentiality",
    "Keywords",
    "File_Size_KB",
    "Case_Related",
    "Privilege_Flag"
]

DOCUMENT_TYPES = [
    "Contract",
    "Email",
    "Court Filing",
    "Financial Record",
    "Legal Notice",
    "Evidence"
]


# Load Generative AI classifier
model = GenAIClassifier()
model.fit(pd.DataFrame(columns=FEATURES))

print("DiscoSynth AI backend started!")
print("Generative AI classifier loaded successfully!")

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

    return jsonify({
        "status": "success",
        "message": "DiscoSynth AI backend is running",
        "models": [
            "Generative AI (LLM) Classifier",
            "Stability AI Stable Image Core"
        ]
    })


# =====================================
# 4. SYNTHETIC DATA GENERATOR
# =====================================

@app.route("/api/generate", methods=["POST"])
def generate_data():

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
        probabilities = model.predict_proba(sample).iloc[0].tolist()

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

if __name__ == "__main__":

    app.run(
        host="127.0.0.1",
        port=5000,
        debug=True
    )
