
import os
import json
import pandas as pd
from pathlib import Path
from dotenv import load_dotenv

from data_generator import generate_synthetic_data


# --------------------------------
# 1. PROJECT PATHS
# --------------------------------

BASE_DIR = Path(__file__).resolve().parent

MODEL_DIR = BASE_DIR / "models"
OUTPUT_DIR = BASE_DIR / "outputs"

MODEL_DIR.mkdir(exist_ok=True)
OUTPUT_DIR.mkdir(exist_ok=True)

METRICS_PATH = OUTPUT_DIR / "model_metrics.json"

# Load environment variables
load_dotenv(BASE_DIR / ".env")

OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")

# --------------------------------
# 2. CLASSIFICATION CONFIG
# --------------------------------

FEATURES = [
    "Document_Type",
    "Confidentiality",
    "Keywords",
    "File_Size_KB",
    "Case_Related",
    "Privilege_Flag"
]

CLASS_LABELS = ["Relevant", "Not Relevant"]

DOCUMENT_TYPES = [
    "Contract",
    "Email",
    "Court Filing",
    "Financial Record",
    "Legal Notice",
    "Evidence"
]

CONFIDENTIALITY_LEVELS = ["Low", "Medium", "High"]

# --------------------------------
# 3. GENERATIVE AI CLASSIFIER
# --------------------------------

class GenAIClassifier:
    """
    Generative AI (LLM) based document classifier.

    Uses OpenAI chat completions when an OPENAI_API_KEY is configured,
    otherwise falls back to a deterministic rule-based classifier so the
    application keeps working without any external API key.
    """

    def __init__(self):
        self.api_key = OPENAI_API_KEY
        self.client = None
        self.model_name = "gpt-4o-mini"

        if self.api_key:
            try:
                from openai import OpenAI
                self.client = OpenAI(api_key=self.api_key)
            except ImportError:
                self.client = None

    # ------------------------------------------------------------
    # Prompt building
    # ------------------------------------------------------------

    def _build_prompt(self, row):
        keywords = str(row.get("Keywords", ""))
        return (
            "You are a legal document classification assistant. "
            "Classify the following legal document as either 'Relevant' or "
            "'Not Relevant' for a legal discovery process.\n\n"
            "Document details:\n"
            f"- Document Type: {row.get('Document_Type')}\n"
            f"- Confidentiality: {row.get('Confidentiality')}\n"
            f"- Keywords: {keywords}\n"
            f"- File Size (KB): {row.get('File_Size_KB')}\n"
            f"- Case Related: {row.get('Case_Related')}\n"
            f"- Privilege Flag: {row.get('Privilege_Flag')}\n\n"
            "Respond with ONLY one word: either 'Relevant' or 'Not Relevant'."
        )

    # ------------------------------------------------------------
    # LLM classification
    # ------------------------------------------------------------

    def _classify_with_llm(self, row):
        if self.client is None:
            return None

        try:
            response = self.client.chat.completions.create(
                model=self.model_name,
                messages=[
                    {
                        "role": "system",
                        "content": "You are a precise legal document classifier."
                    },
                    {
                        "role": "user",
                        "content": self._build_prompt(row)
                    }
                ],
                temperature=0,
                max_tokens=10,
                timeout=30
            )

            content = response.choices[0].message.content.strip()

            for label in CLASS_LABELS:
                if label.lower() in content.lower():
                    return label

            return None
        except Exception:
            return None

    # ------------------------------------------------------------
    # Rule-based fallback classification
    # ------------------------------------------------------------

    def _rule_based_classify(self, row):
        score = 0

        if str(row.get("Case_Related")).lower() in ("true", "1", "yes", "1.0"):
            score += 2

        doc_type = str(row.get("Document_Type", ""))
        if doc_type in ["Court Filing", "Evidence", "Legal Notice"]:
            score += 2
        elif doc_type in ["Contract", "Financial Record"]:
            score += 1

        if str(row.get("Privilege_Flag")).lower() in ("true", "1", "yes", "1.0"):
            score -= 1

        keywords = str(row.get("Keywords", "")).lower()
        strong_keywords = [
            "lawsuit", "petition", "judgment", "hearing", "court",
            "proof", "witness", "exhibit", "investigation",
            "claim", "dispute", "legal action", "obligation", "liability"
        ]
        if any(kw in keywords for kw in strong_keywords):
            score += 1

        return "Relevant" if score >= 2 else "Not Relevant"

    def _classify_row(self, row):
        label = self._classify_with_llm(row)
        if label is None:
            label = self._rule_based_classify(row)
        return label

    # ------------------------------------------------------------
    # Sklearn-compatible interface
    # ------------------------------------------------------------

    def predict(self, X):
        if isinstance(X, pd.DataFrame):
            rows = X.to_dict(orient="records")
        else:
            rows = [dict(zip(self._last_columns, r)) for r in X]

        predictions = [self._classify_row(row) for row in rows]
        return pd.Series(predictions, index=X.index if isinstance(X, pd.DataFrame) else None)

    def predict_proba(self, X):
        if isinstance(X, pd.DataFrame):
            rows = X.to_dict(orient="records")
        else:
            rows = [dict(zip(self._last_columns, r)) for r in X]

        probabilities = []
        for row in rows:
            label = self._classify_row(row)
            probs = [0.5, 0.5]
            if label == "Relevant":
                probs = [0.85, 0.15]
            elif label == "Not Relevant":
                probs = [0.15, 0.85]
            probabilities.append(probs)

        return pd.DataFrame(probabilities, columns=CLASS_LABELS,
                            index=X.index if isinstance(X, pd.DataFrame) else None)

    def fit(self, X, y=None):
        """No-op fit to keep a sklearn-compatible interface. The Gen AI
        model requires no training."""
        if isinstance(X, pd.DataFrame):
            self._last_columns = list(X.columns)
        return self


# --------------------------------
# 4. GENERATE TRAINING DATA + METRICS
# --------------------------------

print("\nDISCOSYNTH AI - GENERATIVE AI")
print("=" * 40)

print("\nGenerating synthetic legal metadata...")

data = generate_synthetic_data(1000)

print("Dataset generated successfully!")
print("Dataset shape:", data.shape)

# --------------------------------
# 5. SELECT INPUT FEATURES
# --------------------------------

X = data[FEATURES]
y = data["Classification"]

print("\nFeatures prepared successfully!")
print("Input shape:", X.shape)
print("Target shape:", y.shape)


# --------------------------------
# 6. INITIALIZE GENERATIVE AI MODEL
# --------------------------------

print("\nInitializing Generative AI Classifier...")

model = GenAIClassifier()
model.fit(X, y)

print("Generative AI model ready!")

if model.client:
    print("LLM backend: OpenAI (" + model.model_name + ")")
else:
    print("LLM backend: rule-based (no OPENAI_API_KEY configured)")


# --------------------------------
# 7. MODEL PREDICTION + METRICS
# --------------------------------

from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42, stratify=y
)

print("\nRunning classification on test set...")

y_pred = model.predict(X_test)

accuracy = accuracy_score(y_test, y_pred)

print("\nMODEL PERFORMANCE")
print("=" * 40)

print("Accuracy:", round(accuracy * 100, 2), "%")

print("\nClassification Report:")

report = classification_report(
    y_test, y_pred, zero_division=0
)

print(report)


# --------------------------------
# 8. CONFUSION MATRIX
# --------------------------------

cm = confusion_matrix(
    y_test, y_pred, labels=["Relevant", "Not Relevant"]
)

print("\nConfusion Matrix:")
print(cm)


# --------------------------------
# 9. SAVE MODEL METRICS
# --------------------------------

metrics = {
    "model_type": "Generative AI (LLM) Classifier",
    "llm_backend": "OpenAI " + model.model_name if model.client else "rule-based",
    "accuracy": round(float(accuracy) * 100, 2),
    "training_records": len(X_train),
    "testing_records": len(X_test),
    "total_records": len(data),
    "classification_report": classification_report(
        y_test, y_pred, output_dict=True, zero_division=0
    ),
    "confusion_matrix": cm.tolist()
}

with open(METRICS_PATH, "w") as file:
    json.dump(metrics, file, indent=4)

print("Model metrics saved successfully!")

print("\nDISCOSYNTH AI GENERATIVE AI MODEL READY!")
