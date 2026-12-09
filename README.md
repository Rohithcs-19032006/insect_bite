# AI-Driven Insect Bite Identification & Classification

> **Preliminary AI-assisted identification — not a medical diagnosis.**  
> This system provides general awareness information only. For any severe, worsening, allergic, or concerning symptoms, seek professional medical attention immediately.

---

## Overview

An accessible web application that classifies insect bite images using deep learning:

| Stage | Technology |
|-------|-----------|
| Dataset | Bug Bite Images — `moonfallidk/bug-bite-images` (Kaggle) |
| Architecture | ConvNeXt-Tiny (final) · EfficientNetV2-S (baseline) |
| Pretraining | SCIN dermatology weights (if available) → ImageNet fallback |
| Loss | Class-weighted CrossEntropyLoss |
| Calibration | Temperature Scaling (post-hoc) |
| Explainability | Grad-CAM |
| Metadata | Rule-based re-ranking |
| Backend | FastAPI |
| Frontend | React + Vite + Tailwind CSS |

### Full Pipeline

```
Kaggle Bug Bite Images
      ↓
Dataset Validation
      ↓
Duplicate / Corruption Check
      ↓
Stratified Train / Val / Test Split (70 / 15 / 15)
      ↓
Training Augmentation (train only)
      ↓
Class-Weighted Training
      ↓
ConvNeXt-Tiny
      ↓
Evaluation
      ↓
Temperature Scaling
      ↓
Calibrated Confidence
      ↓
Grad-CAM
      ↓
Optional Metadata Re-ranking
      ↓
Final Prediction
      ↓
Treatment / Prevention Guidance
      ↓
Medical Disclaimer
```

---

## Prerequisites

| Tool | Version |
|------|---------|
| Python | 3.10+ |
| Node.js | 18+ |
| pip | latest |
| Kaggle account | required for dataset download |
| MongoDB | optional (graceful fallback) |

---

## Step 1 — Clone & Install

```powershell
# Clone
git clone <repo_url>
cd insect-bite-ai

# Python virtual environment
python -m venv venv
venv\Scripts\activate          # Windows
# source venv/bin/activate     # Linux / macOS

# Install Python dependencies (includes kagglehub)
pip install -r requirements.txt

# Install frontend dependencies
cd frontend
npm install
cd ..
```

> **GPU users**: install PyTorch with CUDA support first:
> ```powershell
> pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
> ```

---

## Step 2 — Configure Kaggle Credentials

KaggleHub needs your Kaggle API key.

### Option A — `kaggle.json` (recommended)

1. Go to [https://www.kaggle.com/settings/account](https://www.kaggle.com/settings/account)
2. Scroll to **API** → click **Create New Token**
3. A `kaggle.json` is downloaded — place it at:
   - Windows: `C:\Users\<YourUser>\.kaggle\kaggle.json`
   - Linux/macOS: `~/.kaggle/kaggle.json`

```json
{"username": "your_kaggle_username", "key": "your_api_key"}
```

### Option B — Environment variables

```powershell
$env:KAGGLE_USERNAME = "your_kaggle_username"
$env:KAGGLE_KEY      = "your_api_key"
```

> You must also accept the dataset terms before downloading:  
> [https://www.kaggle.com/datasets/moonfallidk/bug-bite-images](https://www.kaggle.com/datasets/moonfallidk/bug-bite-images)

---

## Step 3 — Configure Environment

```powershell
Copy-Item .env.example .env
# Edit .env to set MONGODB_URI and SECRET_KEY if needed
```

### Recommended PowerShell setup (Windows)

```powershell
# Enable UTF-8 for proper Unicode output (checkmarks, box chars, etc.)
$env:PYTHONUTF8 = "1"
```

---

## Step 4 — Download the Dataset

```powershell
python ml/data/download_dataset.py
```

This command:
1. Downloads `moonfallidk/bug-bite-images` via KaggleHub
2. Auto-detects the class-folder root (handles any nested ZIP structure)
3. Copies all images to `datasets/bug_bite_images/<class>/<image>`
4. Skips download if the dataset is already present (use `--force` to re-download)
5. Automatically runs dataset validation
6. Automatically runs the dataset inspector and prints statistics

**Expected output:**

```
Kaggle dataset     : moonfallidk/bug-bite-images
KaggleHub raw download path: C:\Users\...\kagglehub\datasets\...
Class-folder root detected : ...
Detected N class folder(s) : [...]

Copying to datasets/bug_bite_images/...
  ant                          XXX images  (XXX copied, 0 already present)
  bee                          XXX images  ...
  ...

============================================================
  DOWNLOADED DATASET SUMMARY
============================================================
  Location     : ...datasets/bug_bite_images
  Total Classes: N
  Total Images : XXXX
  ...
```

> Class names, image counts, and distribution are **always computed from the actual dataset** — nothing is hardcoded.

---

## Step 5 — Validate & Inspect

These are run automatically by `download_dataset.py`, but you can also run them manually:

```powershell
# Validate dataset structure
python ml/data/validate_dataset.py --dataset datasets/bug_bite_images

# Inspect dataset statistics
python ml/data/dataset_inspector.py --dataset datasets/bug_bite_images
```

**Inspector output example:**

```
============================================================
  DATASET INSPECTION REPORT
============================================================
  Dataset      : Bug Bite Images
  Root         : ...datasets/bug_bite_images
  Total Images : XXXX
  Total Classes: N
  Corrupt      : 0
  Valid Images : XXXX

============================================================
  CLASS DISTRIBUTION
============================================================
  ant                          XXX  (XX.X%)  ████████████████
  bee                          XXX  (XX.X%)  ████████████████
  ...

============================================================
  CLASS WEIGHTS
============================================================
  Class                    Images    Weight
  -----------------------------------------
  ant                      XXX       X.XXXX
  bee                      XXX       X.XXXX
  ...
```

---

## Step 6 — Train the Model

```powershell
# Train ConvNeXt-Tiny (final model, class-weighted)
python ml/training/train.py --model convnext

# Train EfficientNetV2-S (baseline comparison)
python ml/training/train.py --model efficientnet

# Train with SCIN weights (if available)
python ml/training/train.py --model convnext --scin_weights models/scin_pretrained.pth

# Run all ablation experiments
python ml/training/run_experiments.py --epochs 30
```

> **SCIN weights**: If `models/scin_pretrained.pth` is not found, training falls back to ImageNet weights and prints:
> ```
> SCIN weights: NOT FOUND
> Using fallback pretrained initialization.
> ```
> Results are **never** reported as SCIN-pretrained unless the weights were actually loaded.

Training produces:
- `models/convnext_tiny_weighted_best.pth` — model checkpoint
- `models/convnext_tiny_weighted_best.json` — class names, actual accuracy, metadata
- `experiments/convnext_tiny_weighted_log.json` — epoch-by-epoch history

> The accuracy displayed anywhere in the application comes **directly from the trained model's metadata JSON** — it reflects the actual result of your training run.

---

## Step 7 — Calibrate with Temperature Scaling

```powershell
python ml/training/calibrate.py --dataset datasets/bug_bite_images
```

Outputs:
- `models/temperature_scaler.pth` — learned temperature parameter
- `experiments/reliability_diagram.png` — calibration reliability plot

---

## Step 8 — Evaluate (optional standalone)

```powershell
python ml/evaluation/evaluator.py \
    --model_path models/convnext_tiny_weighted_best.pth \
    --dataset datasets/bug_bite_images \
    --experiment convnext_tiny_weighted
```

Outputs under `experiments/convnext_tiny_weighted/`:
- `metrics.json` — accuracy, precision, recall, F1 per class
- `confusion_matrix_normalised.png`
- `confusion_matrix_raw.png`
- `per_class performance chart`
- `training_curves.png`

---

## Step 9 — Start the Backend

```powershell
uvicorn backend.app.main:app --reload --host 0.0.0.0 --port 8000
```

API docs: [http://localhost:8000/api/docs](http://localhost:8000/api/docs)

| Endpoint | Description |
|----------|-------------|
| `GET /api/health` | System status, model loaded flag |
| `POST /api/predict` | Image upload → full inference pipeline |
| `GET /api/model-info` | Model architecture, dataset, capabilities |
| `GET /api/dashboard` | Research statistics |

**Predict endpoint pipeline:**
```
Image Upload → Validation → Preprocessing → ConvNeXt-Tiny
→ Temperature Scaling → Grad-CAM → Optional Metadata Re-ranking
→ Calibrated Prediction + Guidance
```

---

## Step 10 — Start the Frontend

```powershell
cd frontend
npm install    # only needed once
npm run dev
```

Opens at: [http://localhost:5173](http://localhost:5173)

**Results page displays:**
- Predicted insect-bite class
- Calibrated confidence score
- Top-N predictions with confidence bars
- Grad-CAM visual explanation (heatmap overlay)
- Metadata adjustment notes (if contextual info was provided)
- Treatment / prevention awareness information
- **Medical consultation warning** — always visible
- Disclaimer: *"Preliminary AI-assisted identification — not a medical diagnosis."*

---

## Complete Quick-Start (one block)

```powershell
# 1. Install
pip install -r requirements.txt
cd frontend && npm install && cd ..

# 2. Download dataset
$env:PYTHONUTF8 = "1"
python ml/data/download_dataset.py

# 3. Train
python ml/training/train.py --model convnext

# 4. Calibrate
python ml/training/calibrate.py

# 5. Backend
uvicorn backend.app.main:app --reload

# 6. Frontend (new terminal)
cd frontend && npm run dev
```

---

## Dataset Path Configuration

The dataset path can be overridden without editing code:

| Method | Example |
|--------|---------|
| CLI argument | `python ml/training/train.py --dataset path/to/dataset` |
| Environment variable | `$env:DATASET_DIR = "path/to/dataset"` |
| config.yaml | `dataset: { root: datasets/bug_bite_images }` |

Priority order: **CLI arg → `DATASET_DIR` env var → `config.yaml` → default**

---

## SCIN Pretraining

The Skin Condition Image Network (SCIN) provides dermatology-domain pretrained weights.

- **If available**: place at `models/scin_pretrained.pth` and pass `--scin_weights models/scin_pretrained.pth`
- **If unavailable**: ImageNet pretrained weights are used; training logs `SCIN weights: NOT FOUND`
- Results are **never fabricated** — SCIN usage is reported only when weights were actually loaded

---

## Project Structure

```
insect-bite-ai/
├── ml/
│   ├── config.py                   # Central config (DATASET_DIR, paths, splits)
│   ├── data/
│   │   ├── download_dataset.py     # KaggleHub download utility  ← NEW
│   │   ├── dataset_inspector.py    # Dataset statistics report
│   │   └── validate_dataset.py     # Pre-training validation
│   ├── preprocessing/
│   │   ├── dataset.py              # BugBiteDataset, stratified splits
│   │   └── transforms.py           # Augmentation pipeline
│   ├── models/
│   │   ├── convnext.py             # ConvNeXt-Tiny + SCIN loading
│   │   └── efficientnet.py         # EfficientNetV2-S baseline
│   ├── training/
│   │   ├── train.py                # Main training entry point
│   │   ├── trainer.py              # Training loop
│   │   ├── calibrate.py            # Temperature Scaling
│   │   └── run_experiments.py      # Ablation experiment runner
│   ├── evaluation/
│   │   └── evaluator.py            # Metrics, confusion matrix, charts
│   ├── calibration/
│   │   └── temperature_scaling.py  # Temperature Scaling implementation
│   ├── explainability/
│   │   └── gradcam.py              # Grad-CAM
│   ├── metadata/
│   │   └── reranker.py             # Rule-based metadata re-ranking
│   └── fairness/
│       └── fairness_eval.py        # Fairness evaluation framework
├── backend/
│   └── app/
│       ├── api/                    # FastAPI route handlers
│       ├── services/
│       │   ├── model_service.py    # Singleton inference service
│       │   └── database.py         # MongoDB service
│       ├── utils/
│       │   ├── guidance.py         # First-aid / prevention database
│       │   └── file_validator.py   # Upload security
│       ├── models/schemas.py       # Pydantic response schemas
│       └── main.py                 # FastAPI app
├── frontend/
│   └── src/
│       ├── pages/                  # React pages (Analyze, Results, …)
│       └── components/             # Reusable UI components
├── datasets/
│   └── bug_bite_images/            # Dataset goes here
├── models/                         # Trained model checkpoints
├── experiments/                    # Evaluation results, charts
├── config.yaml                     # Central configuration
├── requirements.txt                # Python dependencies (includes kagglehub)
├── .env.example                    # Environment variable template
└── README.md                       # This file
```

---

## Privacy & Security

- Uploaded images are processed in memory / temporary files only
- Temp files are deleted immediately after prediction
- Original filenames are replaced with UUIDs
- No raw images are stored in the database
- Only prediction metadata is persisted (class, confidence, timestamp)
- No PII is required or collected
- Secrets loaded from environment variables — never hardcoded
- File-type and magic-byte validation on all uploads

---

## Important Notes

> [!IMPORTANT]
> The accuracy displayed in the application comes **directly from the trained model's metadata** — it is the actual value produced by your training run. It is **never hardcoded**.

> [!NOTE]
> Class names, image counts, weights, and distribution are **always computed by inspecting the actual downloaded dataset**. Nothing is hardcoded.

> [!WARNING]
> This system provides **preliminary AI-based information only**. It does **not** constitute a medical diagnosis. For severe, worsening, allergic, or concerning symptoms, seek professional medical attention immediately.
