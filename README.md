# DiscoSynth AI - Legal Intelligence Platform

DiscoSynth AI is a legal document intelligence platform that generates synthetic
legal metadata and classifies legal documents as **Relevant** or **Not Relevant**
for legal discovery and e-discovery workflows. It also includes a generative AI
image generator powered by Stability AI.

---

## Table of Contents

- [Overview](#overview)
- [Architecture](#architecture)
- [Features](#features)
- [Tech Stack](#tech-stack)
- [Project Structure](#project-structure)
- [Setup & Installation](#setup--installation)
- [How to Run](#how-to-run)
- [API Reference](#api-reference)
- [Data Model](#data-model)
- [Classification Logic](#classification-logic)
- [Environment Variables](#environment-variables)
- [Screenshots / Pages](#screenshots--pages)
- [License](#license)

---

## Overview

DiscoSynth AI addresses a common problem in legal discovery: teams need to
classify large volumes of documents quickly, but often lack labeled training
data. This platform:

1. **Generates synthetic legal metadata** so you can train and test without
   touching real confidential records.
2. **Classifies documents** using a trained Random Forest machine-learning model.
3. **Provides analytics** on classification distributions.
4. **Supports batch CSV processing** for bulk document classification.
5. **Generates AI images** from text prompts via Stability AI.

No real client data is required or used.

---

## Architecture

```
DiscoSynthAI/
├── backend/
│   ├── app.py              # Flask REST API
│   ├── model.py            # Trains Random Forest classifier
│   ├── data_generator.py   # Synthetic legal metadata generator
│   ├── requirements.txt    # Python dependencies
│   ├── .env                # (local only) STABILITY_API_KEY
│   ├── models/
│   │   └── DiscoSynth_AI_Model.pkl   # Serialized classifier
│   └── outputs/
│       ├── model_metrics.json        # Training metrics
│       ├── generated_*.csv           # Single-record generation results
│       ├── batch_*.csv               # Batch classification results
│       └── ai_image_*.png            # Generated images
├── frontend/
│   ├── index.html          # Single-page application markup
│   ├── script.js           # Frontend application logic (fetch API calls)
│   └── style.css           # Custom CSS design system
└── README.md
```

### Data flow

1. `backend/model.py` runs `data_generator.generate_synthetic_data(1000)`,
   builds a scikit-learn `Pipeline` (preprocessing + Random Forest), trains it,
   evaluates it, and saves the artifact to `models/DiscoSynth_AI_Model.pkl`.
2. `backend/app.py` loads that pickle at startup and exposes REST endpoints.
3. `frontend/` calls those endpoints via `fetch()` and renders results with
   Chart.js.

---

## Features

| Feature | Description |
|---------|-------------|
| Synthetic data generator | Creates up to 1,000 synthetic legal document records with realistic metadata |
| Single document classification | Classify one document via form; returns prediction + confidence |
| Batch CSV classification | Upload a CSV with the 6 required features; get classified results back |
| Analytics dashboard | Relevant vs. Not Relevant counts and document-type distribution (Chart.js) |
| AI image generator | Generate images from text prompts using Stability AI Stable Image Core |
| File downloads | Download generated CSV results and images |

---

## Tech Stack

### Backend (Python)
- **Flask** - web framework and REST API
- **Flask-CORS** - cross-origin requests from the browser frontend
- **pandas / numpy** - data manipulation
- **scikit-learn** - Random Forest classifier, preprocessing, metrics
- **joblib** - model serialization
- **faker** - synthetic names/emails/dates
- **python-dotenv** - environment variable loading
- **requests** - Stability AI API calls
- **gunicorn** - production WSGI server

### Frontend
- **HTML5 / CSS3** - custom design system (no framework)
- **Chart.js** - analytics charts (loaded via CDN)

---

## Project Structure

### `backend/model.py`
Trains the Random Forest classifier:
- Generates 1,000 synthetic legal records
- Selects 6 input features + `Classification` target
- Stratified 80/20 train/test split
- `ColumnTransformer` preprocessing:
  - `OneHotEncoder` for `Document_Type`, `Confidentiality`
  - `TfidfVectorizer` for `Keywords`
  - `passthrough` for `File_Size_KB`, `Case_Related`, `Privilege_Flag`
- `RandomForestClassifier(n_estimators=300, class_weight="balanced")`
- Saves model to `models/DiscoSynth_AI_Model.pkl`
- Saves metrics to `outputs/model_metrics.json`

### `backend/app.py`
Flask REST API with these endpoints:

| Endpoint | Method | Purpose |
|----------|--------|---------|
| `/` | GET | Serve frontend `index.html` |
| `/<path:filename>` | GET | Serve static frontend assets |
| `/api/health` | GET | Health check + active model list |
| `/api/generate` | POST | Generate synthetic data + classify it |
| `/api/classify` | POST | Classify a single document |
| `/api/analytics` | GET | Classification & document-type stats |
| `/api/batch` | POST | Upload & classify a CSV in batch |
| `/api/generate-image` | POST | Generate an image via Stability AI |
| `/api/generated-image/<f>` | GET | Serve a generated image |
| `/api/download/<f>` | GET | Download a generated CSV |

### `backend/data_generator.py`
Produces synthetic legal metadata:
- 11 output columns (Document_ID through Classification)
- Classification derived from a scoring heuristic:
  - +2 Case_Related
  - +2 Court Filing / Evidence / Legal Notice
  - +1 Contract / Financial Record
  - -1 Privilege_Flag
  - "Relevant" if score >= 2

### `frontend/index.html`
Single-page application with 6 sections:
- Dashboard, Synthetic Data, AI Classification, Batch Classification,
  Analytics, AI Image Generator

### `frontend/script.js`
Frontend logic: page navigation, API calls via `fetch()`, result rendering,
Chart.js charts.

### `frontend/style.css`
Custom CSS design system with CSS variables, responsive breakpoints
(1100px / 850px / 750px).

---

## Setup & Installation

### Prerequisites
- Python 3.10+
- pip

### 1. Clone the repository

```bash
git clone https://github.com/AP24110010252/DiscoSynthAI.git
cd DiscoSynthAI
```

### 2. Create a virtual environment (recommended)

```bash
python3 -m venv backend/venv
source backend/venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r backend/requirements.txt
```

### 4. Configure environment variables

Create `backend/.env` (this file is gitignored and never uploaded):

```env
STABILITY_API_KEY=your_stability_ai_api_key
```

The `STABILITY_API_KEY` is **only required** for the AI Image Generator.
Classification works without it.

---

## How to Run

### Step 1: Train the model

From the `backend/` directory:

```bash
python3 model.py
```

This creates `models/DiscoSynth_AI_Model.pkl` and `outputs/model_metrics.json`.

### Step 2: Start the backend

```bash
python3 app.py
```

The API runs on `http://127.0.0.1:5000`.

### Step 3: Open the frontend

Open `frontend/index.html` in a browser, or visit
`http://127.0.0.1:5000/` (Flask serves the frontend).

---

## API Reference

### `GET /api/health`
Health check. Returns status and active models.

### `POST /api/generate`
Body: `{ "number": 100 }` (10–1000)
Generates synthetic records, classifies them, returns summary + download URL.

### `POST /api/classify`
Body (JSON) with all 6 features:
```json
{
  "Document_Type": "Court Filing",
  "Confidentiality": "High",
  "Keywords": "lawsuit, judgment",
  "File_Size_KB": 1200,
  "Case_Related": true,
  "Privilege_Flag": false
}
```
Returns `{ prediction, confidence, message }`.

### `GET /api/analytics`
Returns classification counts and document-type distribution for 1,000
synthetic records.

### `POST /api/batch`
Form upload (`file`). CSV must contain all 6 feature columns.
Returns summary + download URL for classified results.

### `POST /api/generate-image`
Body: `{ "prompt": "..." }`. Requires `STABILITY_API_KEY`.
Returns an image URL.

---

## Data Model

The classifier uses 6 input features:

| Feature | Type | Example values |
|---------|------|----------------|
| Document_Type | categorical | Contract, Email, Court Filing, Financial Record, Legal Notice, Evidence |
| Confidentiality | categorical | Low, Medium, High |
| Keywords | text | "agreement, obligation, signature" |
| File_Size_KB | numeric | 50 – 5000 |
| Case_Related | boolean | true / false |
| Privilege_Flag | boolean | true / false |

Target: `Classification` — `"Relevant"` or `"Not Relevant"`.

---

## Classification Logic

The synthetic labels (and therefore what the model learns) follow this
heuristic:

```
score = 0
if Case_Related:           score += 2
if type in [Court Filing, Evidence, Legal Notice]: score += 2
if type in [Contract, Financial Record]: score += 1
if Privilege_Flag:         score -= 1

Classification = "Relevant" if score >= 2 else "Not Relevant"
```

The Random Forest learns to reproduce this pattern from the features.

---

## Environment Variables

| Variable | Required | Purpose |
|----------|----------|---------|
| `STABILITY_API_KEY` | No (only for image gen) | Stability AI API key for `/api/generate-image` |

Store in `backend/.env`. Never commit this file (it is in `.gitignore`).

---

## Screenshots / Pages

| Page | Purpose |
|------|---------|
| Dashboard | Welcome card, overview stats, quick-action buttons |
| Synthetic Data | Generate classified legal metadata records |
| AI Classification | Classify one document via form |
| Batch Classification | Upload CSV, download classified results |
| Analytics | Relevant/Not Relevant + document-type charts |
| AI Image Generator | Text-to-image via Stability AI |

---

## License

For research and demonstration purposes.
