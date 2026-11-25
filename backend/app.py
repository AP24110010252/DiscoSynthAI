
import os
import uuid
import json
import joblib
import pandas as pd

from pathlib import Path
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

BASE_DIR = Path(__file__).resolve().parent
PROJECT_DIR = BASE_DIR.parent
FRONTEND_DIR = PROJECT_DIR / "frontend"

MODEL_PATH = BASE_DIR / "models" / "DiscoSynth_AI_Model.pkl"
OUTPUT_DIR = BASE_DIR / "outputs"

OUTPUT_DIR.mkdir(exist_ok=True)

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

# Load trained AI model
if not MODEL_PATH.exists():
    raise FileNotFoundError(
        "AI model not found. Run python3 model.py first."
    )

model = joblib.load(MODEL_PATH)

print("DiscoSynth AI backend started!")
print("Random Forest model loaded successfully!")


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
        "model": "Random Forest Classifier"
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

        # Use the trained AI model for predictions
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

        required = FEATURES

        missing = [
            field for field in required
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

    try:
        # Generate a synthetic dataset for analytics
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
# 8. DOWNLOAD CSV RESULTS
# =====================================

@app.route("/api/download/<filename>", methods=["GET"])
def download_file(filename):

    safe_name = secure_filename(filename)

    file_path = OUTPUT_DIR / safe_name

    if not file_path.is_file():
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
# 9. RUN FLASK SERVER
# =====================================

if __name__ == "__main__":

    app.run(
        host="127.0.0.1",
        port=5000,
        debug=True
    )
