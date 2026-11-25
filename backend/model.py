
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


# --------------------------------
# 1. PROJECT PATHS
# --------------------------------

BASE_DIR = Path(__file__).resolve().parent

MODEL_DIR = BASE_DIR / "models"
OUTPUT_DIR = BASE_DIR / "outputs"

MODEL_DIR.mkdir(exist_ok=True)
OUTPUT_DIR.mkdir(exist_ok=True)

MODEL_PATH = MODEL_DIR / "DiscoSynth_AI_Model.pkl"


# --------------------------------
# 2. GENERATE TRAINING DATA
# --------------------------------

print("\nDISCOSYNTH AI")
print("=" * 40)

print("\nGenerating synthetic legal metadata...")

data = generate_synthetic_data(1000)

print("Dataset generated successfully!")
print("Dataset shape:", data.shape)


# --------------------------------
# 3. SELECT INPUT FEATURES
# --------------------------------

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


# --------------------------------
# 4. SPLIT TRAINING AND TEST DATA
# --------------------------------

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print("\nTraining records:", len(X_train))
print("Testing records:", len(X_test))


# --------------------------------
# 5. DATA PREPROCESSING
# --------------------------------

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


# --------------------------------
# 6. RANDOM FOREST MODEL
# --------------------------------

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


# --------------------------------
# 7. TRAIN MODEL
# --------------------------------

print("\nTraining Random Forest Model...")

model.fit(X_train, y_train)

print("Model trained successfully!")


# --------------------------------
# 8. MODEL PREDICTION
# --------------------------------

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


# --------------------------------
# 9. CONFUSION MATRIX
# --------------------------------

cm = confusion_matrix(
    y_test,
    y_pred,
    labels=["Relevant", "Not Relevant"]
)

print("\nConfusion Matrix:")
print(cm)


# --------------------------------
# 10. SAVE TRAINED MODEL
# --------------------------------

joblib.dump(model, MODEL_PATH)

print("\nAI Model saved successfully!")
print("Model location:", MODEL_PATH)


# --------------------------------
# 11. SAVE MODEL METRICS
# --------------------------------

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
