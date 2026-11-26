
"""
================================================================================
DISCOSYNTH AI - LEGAL INTELLIGENCE PLATFORM
================================================================================

DESCRIPTION:
    DiscoSynth AI is a legal document intelligence platform that generates
    synthetic legal metadata and classifies legal documents as either
    "Relevant" or "Not Relevant" for legal discovery and e-discovery workflows.

    The backend consists of:
    1. data_generator.py   - Produces synthetic legal document metadata records.
    2. model.py            - Trains a Random Forest classifier on the synthetic
                             data and serializes it to disk (joblib).
    3. app.py              - Flask REST API serving classification, data
                             generation, analytics, batch processing, and
                             generative AI image endpoints.

CLASSIFICATION TARGET:
    Two classes: "Relevant" and "Not Relevant".
    A document is considered Relevant when it is likely to be material to a
    legal case or discovery process.

INPUT FEATURES (6):
    - Document_Type     : Category of the legal document (Contract, Email,
                          Court Filing, Financial Record, Legal Notice, Evidence)
    - Confidentiality   : Sensitivity level (Low, Medium, High)
    - Keywords          : Comma-separated legal keywords extracted from the doc
    - File_Size_KB      : Numeric file size in kilobytes
    - Case_Related      : Boolean flag indicating case relevance
    - Privilege_Flag    : Boolean flag indicating attorney-client privilege

MODEL:
    Random Forest Classifier (300 estimators, balanced class weights)
    wrapped in a scikit-learn Pipeline with:
      - OneHotEncoder       for categorical features (Document_Type, Confidentiality)
      - TfidfVectorizer     for text features (Keywords)
      - passthrough         for numeric features (File_Size_KB, Case_Related,
                          Privilege_Flag)

OUTPUTS:
    - models/DiscoSynth_AI_Model.pkl   : Serialized trained pipeline
    - outputs/model_metrics.json        : Training/evaluation metrics

USAGE:
    1. Train the model:   python3 model.py
    2. Start the API:     python3 app.py
    3. Open frontend:     frontend/index.html (served by Flask)

ENVIRONMENT:
    Create a backend/.env file with:
      STABILITY_API_KEY=your_stability_ai_key   (optional, for image generation)
"""

import os
import json
import joblib
import pandas as pd

from pathlib import Path

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)

from data_generator import generate_synthetic_data


# ==============================================================================
# 1. PROJECT PATHS
# ==============================================================================
# All filesystem paths are resolved relative to this file's location so the
# application works regardless of the current working directory.

BASE_DIR = Path(__file__).resolve().parent

# Directory where the trained model pickle is stored
MODEL_DIR = BASE_DIR / "models"

# Directory where generated CSVs and metrics JSON are written
OUTPUT_DIR = BASE_DIR / "outputs"

# Ensure both directories exist at import time
MODEL_DIR.mkdir(exist_ok=True)
OUTPUT_DIR.mkdir(exist_ok=True)

# Full path to the serialized model artifact
MODEL_PATH = MODEL_DIR / "DiscoSynth_AI_Model.pkl"


# ==============================================================================
# 2. GENERATE TRAINING DATA
# ==============================================================================
# Synthetic legal metadata is produced by data_generator.generate_synthetic_data.
# This avoids dependence on real, potentially sensitive legal records while
# providing a realistic distribution for training and testing.

print("\nDISCOSYNTH AI")
print("=" * 40)

print("\nGenerating synthetic legal metadata...")

data = generate_synthetic_data(1000)

print("Dataset generated successfully!")
print("Dataset shape:", data.shape)


# ==============================================================================
# 3. SELECT INPUT FEATURES
# ==============================================================================
# The six features below are the model inputs. The target column is
# "Classification".

features = [
    "Document_Type",
    "Confidentiality",
    "Keywords",
    "File_Size_KB",
    "Case_Related",
    "Privilege_Flag"
]

X = data[features]

y = data["Classification"]

print("\nFeatures prepared successfully!")
print("Input shape:", X.shape)
print("Target shape:", y.shape)


# ==============================================================================
# 4. SPLIT TRAINING AND TEST DATA
# ==============================================================================
# 80/20 stratified split preserves the class distribution in both sets so
# evaluation metrics are representative.

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print("\nTraining records:", len(X_train))
print("Testing records:", len(X_test))


# ==============================================================================
# 5. DATA PREPROCESSING
# ==============================================================================
# A ColumnTransformer applies different transformations to different column
# groups inside a single scikit-learn Pipeline:
#
#   * "category"  - OneHotEncoder for Document_Type and Confidentiality
#   * "text"      - TfidfVectorizer for the Keywords text field
#   * "numeric"   - passthrough for File_Size_KB, Case_Related, Privilege_Flag

preprocessor = ColumnTransformer(
    transformers=[
        (
            "category",
            OneHotEncoder(handle_unknown="ignore"),
            ["Document_Type", "Confidentiality"]
        ),
        (
            "text",
            TfidfVectorizer(),
            "Keywords"
        ),
        (
            "numeric",
            "passthrough",
            [
                "File_Size_KB",
                "Case_Related",
                "Privilege_Flag"
            ]
        )
    ]
)


# ==============================================================================
# 6. RANDOM FOREST MODEL
# ==============================================================================
# The classifier is a Random Forest with 300 trees and balanced class weights
# to mitigate any imbalance between Relevant and Not Relevant classes. It is
# wrapped in a Pipeline so preprocessing and modeling are applied together.

model = Pipeline([
    ("preprocessing", preprocessor),

    (
        "classifier",
        RandomForestClassifier(
            n_estimators=300,
            class_weight="balanced",
            random_state=42
        )
    )
])


# ==============================================================================
# 7. TRAIN MODEL
# ==============================================================================

print("\nTraining Random Forest Model...")

model.fit(X_train, y_train)

print("Model trained successfully!")


# ==============================================================================
# 8. MODEL PREDICTION
# ==============================================================================

y_pred = model.predict(X_test)

accuracy = accuracy_score(y_test, y_pred)

print("\nMODEL PERFORMANCE")
print("=" * 40)

print("Accuracy:", round(accuracy * 100, 2), "%")

print("\nClassification Report:")

report = classification_report(
    y_test,
    y_pred,
    zero_division=0
)

print(report)


# ==============================================================================
# 9. CONFUSION MATRIX
# ==============================================================================

cm = confusion_matrix(
    y_test,
    y_pred,
    labels=["Relevant", "Not Relevant"]
)

print("\nConfusion Matrix:")
print(cm)


# ==============================================================================
# 10. SAVE TRAINED MODEL
# ==============================================================================
# The full Pipeline (preprocessor + classifier) is serialized with joblib so
# app.py can load it and perform inference without retraining.

joblib.dump(model, MODEL_PATH)

print("\nAI Model saved successfully!")
print("Model location:", MODEL_PATH)


# ==============================================================================
# 11. SAVE MODEL METRICS
# ==============================================================================
# Metrics (accuracy, per-class report, confusion matrix) are written to JSON
# for inspection and dashboard display.

metrics = {
    "accuracy": round(float(accuracy) * 100, 2),
    "training_records": len(X_train),
    "testing_records": len(X_test),
    "total_records": len(data),
    "classification_report": classification_report(
        y_test,
        y_pred,
        output_dict=True,
        zero_division=0
    ),
    "confusion_matrix": cm.tolist()
}

metrics_path = OUTPUT_DIR / "model_metrics.json"

with open(metrics_path, "w") as file:
    json.dump(metrics, file, indent=4)

print("Model metrics saved successfully!")

print("\nDISCOSYNTH AI MODEL TRAINING COMPLETED!")
