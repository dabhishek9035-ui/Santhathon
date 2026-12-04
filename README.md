# Skin Cancer Detection ML System

End-to-end dermoscopic skin lesion classification system trained on **HAM10000** (7 classes) and evaluated on an additional **2,000-image external validation & test dataset**.

## Tech Stack
- **ML & Pipelines**: PyTorch, `timm` (EfficientNetV2), Albumentations, OpenCV, scikit-learn
- **Backend**: Flask REST API (`backend/`)
- **Frontend**: React + Vite + TypeScript (`frontend/`)

## Repository Structure

```text
skin/
├── configs/                 # YAML configs for data, training, and inference
├── data/                    # All datasets (ignored by Git)
│   ├── raw/
│   │   ├── ham10000/        # HAM10000 training images + HAM10000_metadata.csv
│   │   └── external_eval/   # Additional 2,000 images + metadata.csv (val/test)
│   ├── interim/             # Validated manifests from ingestion
│   ├── processed/           # Preprocessed images (train/, val/, test/)
│   └── splits/              # Final train.csv, val.csv, test.csv manifests
├── pipelines/
│   ├── ingestion/           # HAM10000 & external dataset validation + leakage guard
│   ├── preprocessing/       # Shades of Gray color constancy, DullRazor hair removal, splits
│   └── training/            # PyTorch Dataset, timm model, training & evaluation loops
├── models/
│   ├── checkpoints/         # Saved .pth weights & metrics
│   └── exported/            # Exported production artifacts (ONNX / TorchScript)
├── backend/                 # Flask API (/api/health, /api/predict)
├── frontend/                # React + Vite + TypeScript UI
├── scripts/                 # End-to-end CLI pipeline runner
├── notebooks/               # EDA & experimentation
└── tests/                   # Unit & API tests
```

## Quick Start

### 1. Environment Setup
```bash
python -m venv .venv
.venv\Scripts\activate        # Windows PowerShell
pip install -r requirements.txt
copy .env.example .env
```

### 2. Add Your Datasets
Place the datasets inside `data/raw/` following [data/README.md](data/README.md):
- **Training**: `data/raw/ham10000/` (`HAM10000_metadata.csv` + image folders)
- **Validation & Test (2,000 images)**: `data/raw/external_eval/` (`metadata.csv` + images)

### 3. Run Data Pipelines & Training
```bash
# Run individual stages:
python scripts/run_pipeline.py --stage ingest
python scripts/run_pipeline.py --stage preprocess
python scripts/run_pipeline.py --stage train
python scripts/run_pipeline.py --stage evaluate

# Or run all stages end-to-end:
python scripts/run_pipeline.py --stage all
```

### 4. Start Backend (Flask)
```bash
python -m backend.app
```
API runs at `http://localhost:5000` (`GET /api/health`, `POST /api/predict`).

### 5. Start Frontend (React + Vite)
```bash
cd frontend
npm install
npm run dev
```
UI runs at `http://localhost:5173` and proxies `/api` requests to Flask.

Scan guide uses the local Ollama service at `127.0.0.1:11434`. Install the
requested model with `ollama pull qwen2.5-coder:7b` and keep Ollama running.
The browser calls `POST /api/guide` on Flask. Each question includes the current
page, open atlas entry or report, and up to four earlier exchanges. Flask adds
the seven disease guides and instructions for interpreting model scores.
Uploaded images and unrelated history entries stay out of the chat request.

### 6. Run Tests
```bash
pytest
```

> **Disclaimer**: This system is intended for research and educational purposes only and is not a substitute for professional dermatological diagnosis.
