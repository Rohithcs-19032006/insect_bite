════════════════════════════════════════════════════════════════════
  AI-DRIVEN INSECT BITE IDENTIFICATION & CLASSIFICATION
  Using Deep Learning & Computer Vision
  Academic Project — Phase II  |  CSE (Data Science)
════════════════════════════════════════════════════════════════════

IMPORTANT DISCLAIMER
──────────────────────────────────────────────────────────────────
This system provides preliminary AI-based information ONLY.
It does NOT constitute a medical diagnosis or treatment advice.
For any severe, worsening, allergic, or concerning symptoms,
seek professional medical attention immediately.

────────────────────────────────────────────────────────────────────
1. PROJECT OVERVIEW
────────────────────────────────────────────────────────────────────

An accessible AI-based web application that:
  1. Accepts insect bite images from users
  2. Validates and preprocesses the image
  3. Classifies the bite using ConvNeXt-Tiny
  4. Produces calibrated confidence via Temperature Scaling
  5. Generates Grad-CAM visual explanations
  6. Optionally refines predictions via rule-based metadata re-ranking
  7. Provides general first-aid awareness and prevention guidance
  8. Clearly states this is NOT a medical diagnosis tool

────────────────────────────────────────────────────────────────────
2. FINAL METHODOLOGY
────────────────────────────────────────────────────────────────────

Dataset       : Bug Bite Images (Kaggle)
Architecture  : ConvNeXt-Tiny (final selected model)
Baseline      : EfficientNetV2-S (comparison)
Pretraining   : SCIN dermatology domain pretraining (if weights available)
               → Falls back to ImageNet if SCIN weights are not provided
               → Results are NOT reported as SCIN-pretrained unless
                 weights were actually loaded at training time
Loss          : Class-weighted CrossEntropyLoss (weights auto-calculated)
Calibration   : Temperature Scaling (post-hoc, fit on validation set)
Explainability: Grad-CAM (ConvNeXt-Tiny target layer)
Metadata      : Rule-based re-ranking (not deep multimodal fusion)

Pipeline:
  Bug Bite Images (Kaggle)
       ↓
  Preprocessing (224×224, ImageNet normalisation)
       ↓
  SCIN Dermatology Pretraining (if available, else ImageNet)
       ↓
  ConvNeXt-Tiny
       ↓
  Class-Weighted Training
       ↓
  Evaluation
       ↓
  Temperature Scaling
       ↓
  Grad-CAM
       ↓
  Metadata Re-ranking (optional)

NOTE ON REPORTED ACCURACY:
  The actual accuracy is determined by running the training pipeline
  on the Kaggle dataset. Results are recorded in experiments/ and
  reported from the trained model's metadata — not hardcoded.

────────────────────────────────────────────────────────────────────
3. PROJECT STRUCTURE
────────────────────────────────────────────────────────────────────

insect-bite-ai/
│
├── frontend/                   React + Vite + Tailwind CSS
│   ├── src/
│   │   ├── components/         Reusable UI components
│   │   ├── pages/              Route pages
│   │   ├── context/            React context (AnalysisContext)
│   │   └── utils/              API client, helpers
│   └── package.json
│
├── backend/                    Python FastAPI backend
│   └── app/
│       ├── api/                Route handlers (predict, health, etc.)
│       ├── services/           ModelService, DatabaseService
│       ├── utils/              File validator, guidance database
│       ├── models/             Pydantic schemas
│       └── main.py             FastAPI application entry point
│
├── ml/                         Machine learning pipeline
│   ├── config.py               Central ML configuration
│   ├── data/                   Dataset inspection & validation
│   ├── preprocessing/          Transforms, BugBiteDataset
│   ├── models/                 EfficientNetV2-S, ConvNeXt-Tiny
│   ├── training/               Trainer, train.py, calibrate.py
│   ├── evaluation/             Metrics, confusion matrix, curves
│   ├── calibration/            Temperature Scaling
│   ├── explainability/         Grad-CAM
│   ├── metadata/               Rule-based re-ranker
│   └── fairness/               Fairness evaluation framework
│
├── datasets/                   Dataset directory (images excluded from git)
│   └── bug_bite_images/        ← Place Kaggle dataset here
│       └── README.txt          Dataset setup instructions
│
├── models/                     Saved model weights (excluded from git)
│   └── checkpoints/
│
├── experiments/                Training logs, metrics, charts
│
├── config.yaml                 Central configuration
├── requirements.txt            Python dependencies
├── .env.example                Environment variable template
└── README.txt                  This file

────────────────────────────────────────────────────────────────────
4. PREREQUISITES
────────────────────────────────────────────────────────────────────

  - Python 3.10+
  - Node.js 18+
  - MongoDB (optional — system degrades gracefully without it)

────────────────────────────────────────────────────────────────────
5. DATASET SETUP
────────────────────────────────────────────────────────────────────

Step 1: Download the Bug Bite Images dataset from Kaggle

    Go to: https://www.kaggle.com/datasets/ (search "Bug Bite Images")
    Download the dataset ZIP file.

Step 2: Extract into:

    datasets/bug_bite_images/

    Expected structure:
        datasets/
        └── bug_bite_images/
            ├── ant/
            ├── bee/
            ├── flea/
            ├── mosquito/
            ├── spider/
            ├── tick/
            ├── wasp/
            └── (other classes)

    NOTE: If Kaggle extracts to a nested sub-folder
    (datasets/bug_bite_images/bug_bite_images/...), the code
    auto-detects and resolves this. No manual file moving needed.

Step 3: Inspect the dataset

    python ml/data/dataset_inspector.py --dataset datasets/bug_bite_images

    Verify:
      - Number of classes detected
      - Number of images counted
      - Corrupt images identified
      - Class distribution and weights shown

Step 4: Validate before training

    python ml/data/validate_dataset.py --dataset datasets/bug_bite_images

    This checks dataset integrity and gives clear errors if anything is wrong.

────────────────────────────────────────────────────────────────────
6. INSTALLATION
────────────────────────────────────────────────────────────────────

Step 1: Create Python virtual environment

    python -m venv venv
    venv\Scripts\activate          (Windows)
    source venv/bin/activate       (Linux / macOS)

Step 2: Install Python dependencies

    pip install -r requirements.txt

    NOTE: Install PyTorch with CUDA if GPU is available:
    pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121

Step 3: Install frontend dependencies

    cd frontend
    npm install
    cd ..

Step 4: Configure environment

    Copy .env.example to .env and set:
      - MONGODB_URI (if using MongoDB)
      - SECRET_KEY (generate a random string)

────────────────────────────────────────────────────────────────────
7. MODEL TRAINING
────────────────────────────────────────────────────────────────────

Step 5: Train the final ConvNeXt-Tiny model (class-weighted)

    python ml/training/train.py --model convnext

    Optional flags:
      --dataset datasets/bug_bite_images    # override dataset path
      --epochs 50                           # override epoch count
      --scin_weights models/scin_pretrained.pth  # SCIN weights if available
      --no_class_weights                    # ablation: disable weighting

    NOTE: If SCIN weights are not provided, the system falls back to
    ImageNet pretrained weights and logs a clear warning. Results are
    NOT reported as SCIN-pretrained unless weights were actually loaded.

    Train EfficientNetV2-S baseline:
      python ml/training/train.py --model efficientnet

    Run all ablation experiments:
      python ml/training/run_experiments.py --epochs 30

Step 6: Calibrate with Temperature Scaling

    python ml/training/calibrate.py \
        --model_path models/convnext_tiny_weighted_best.pth

    Outputs:
      - models/temperature_scaler.pth
      - experiments/reliability_diagram.png

────────────────────────────────────────────────────────────────────
8. RUNNING THE BACKEND
────────────────────────────────────────────────────────────────────

Step 7: Start the backend API

    uvicorn backend.app.main:app --reload --host 0.0.0.0 --port 8000

    API docs: http://localhost:8000/api/docs

    Endpoints:
      GET  /api/health        System status
      POST /api/predict       Run prediction (image + optional metadata)
      GET  /api/model-info    Model and pipeline information
      GET  /api/dashboard     Research dashboard (admin)

────────────────────────────────────────────────────────────────────
9. RUNNING THE FRONTEND
────────────────────────────────────────────────────────────────────

Step 8: Start the frontend

    cd frontend
    npm install        (if not done yet)
    npm run dev

    Opens at: http://localhost:5173

    Pages:
      /           Home — overview and CTA
      /analyze    Upload image + optional metadata
      /results    Prediction results with Grad-CAM
      /history    Session analysis history
      /education  Insect bite educational information
      /about      Project architecture and scope
      /dashboard  Research/admin dashboard

────────────────────────────────────────────────────────────────────
10. EVALUATION
────────────────────────────────────────────────────────────────────

Run standalone evaluation on test set:

    python ml/evaluation/evaluator.py \
        --model_path models/convnext_tiny_weighted_best.pth \
        --dataset_root datasets/bug_bite_images

    Outputs (saved to experiments/):
      - metrics.json
      - confusion_matrix_normalised.png
      - confusion_matrix_raw.png
      - per_class performance chart
      - training curves

NOTE ON REPORTED ACCURACY:
  The accuracy displayed by the system is the ACTUAL value produced by
  the trained model. It is read from models/convnext_tiny_weighted_best.json
  which is created during training. No value is hardcoded.

────────────────────────────────────────────────────────────────────
11. SCIN PRETRAINING NOTE
────────────────────────────────────────────────────────────────────

The Skin Condition Image Network (SCIN) provides domain-adapted
weights trained on dermatology images.

If SCIN weights ARE available:
  Place the .pth file at: models/scin_pretrained.pth
  OR set: SCIN_WEIGHTS_PATH=path/to/weights.pth
  Run training with --scin_weights models/scin_pretrained.pth
  Results will report "SCIN + ImageNet pretrained"

If SCIN weights are NOT available:
  The system falls back to ImageNet pretrained weights
  Training displays: "SCIN weights: NOT FOUND"
  Results MUST NOT be reported as SCIN-pretrained

This design ensures academic honesty — results are never fabricated.

────────────────────────────────────────────────────────────────────
12. RUNNING TESTS
────────────────────────────────────────────────────────────────────

Backend + ML tests:
    pytest tests/ -v

Frontend tests (from frontend/ directory):
    npm test

────────────────────────────────────────────────────────────────────
13. PRIVACY & SECURITY
────────────────────────────────────────────────────────────────────

  - Uploaded images are processed in-memory / temp files only
  - Temp files are deleted immediately after processing
  - Original filenames are replaced with UUIDs
  - No raw images are stored in the database
  - Only prediction metadata is persisted
  - No PII is required or collected
  - Secrets are loaded from environment variables (never hard-coded)
  - File type and magic-byte validation prevents malicious uploads

────────────────────────────────────────────────────────────────────
14. DATASET CONFIGURATION OVERRIDE
────────────────────────────────────────────────────────────────────

The dataset path can be overridden without editing code:

  Via environment variable:
    DATASET_DIR=path/to/dataset python ml/training/train.py

  Via CLI argument:
    python ml/training/train.py --dataset path/to/dataset
    python ml/data/dataset_inspector.py --dataset path/to/dataset
    python ml/data/validate_dataset.py --dataset path/to/dataset

  Via config.yaml:
    dataset:
      root: datasets/bug_bite_images

  Priority order: CLI arg → DATASET_DIR env var → config.yaml

════════════════════════════════════════════════════════════════════









c:\Users\rohit\Desktop\projects\insect bite
venv\Scripts\python.exe -m uvicorn backend.app.main:app --reload --host 0.0.0.0 --port 8000

c:\Users\rohit\Desktop\projects\insect bite\frontend
npm run dev


Start-Sleep -Seconds 14
PS C:\Users\rohit\Desktop\projects\insect bite> Start-Sleep -Seconds 14