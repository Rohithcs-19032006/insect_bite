# BiteVision AI — IEEE Paper Verified Values
**Generated:** 2026-09-17  
**Status:** All values verified from actual project files. Nothing estimated or fabricated.  
**Source authority:** filesystem counts, training logs, checkpoint metadata, source code.

---

## IMPORTANT: No Paper Draft Found

No `.tex`, `.docx`, or other paper draft file exists in the project.  
All tables, values, and figures below are ready to be inserted into a new paper draft.  
Placeholders from any existing draft: **N/A — no draft found**.

---

## Table I — Dataset Class Distribution

**Source:** Filesystem count at training time (`datasets/insect_bite/processed/`)  
**Training-time counts used** (files with valid extensions `.jpg/.jpeg/.png/.bmp/.webp`):

| Class     | Train | Validation | Test | **Total** |
|-----------|------:|----------:|-----:|----------:|
| ants      |    98 |         21 |   22 |     **141** |
| bed_bugs  |   125 |         26 |   28 |     **179** |
| chiggers  |   112 |         24 |   24 |     **160** |
| mosquitos |    95 |         20 |   22 |     **137** |
| ticks     |   141 |         30 |   31 |     **202** |
| **TOTAL** | **571** | **121** | **127** | **819** |

**Split ratios:** 70% / 15% / 15% stratified  
**Random seed:** 42  
**Split method:** Pre-split static filesystem (`prepare_insect_dataset.py`)  
**Source file:** `experiments/final_project_audit.md`, confirmed via `BugBiteDataset._build_samples()`

**DISCREPANCY NOTE:** Current filesystem contains 826 images (576/122/128).  
The difference of 7 images = 7 extension-less JPEG files in `mosquitos/train/`  
(e.g., `mosquito_1`, `mosquito_5`). These are excluded by the dataset loader  
(`VALID_EXTENSIONS` check). All training used 571/121/127 = 819 images.  
Use 819 in the paper. State the 7 excluded files as a limitation.

---

## Table II — Experimental Configuration

**Sources:** `models/insect_bite/convnext_tiny_aug_reg_best.pth` (checkpoint config),  
`ml/preprocessing/transforms.py`, `ml/training/train.py`, Python/torch version queries.

### Hardware & Software Environment

| Parameter | Value | Source |
|---|---|---|
| Operating System | Windows 11 (10.0.26200) | `platform.platform()` |
| Python Version | 3.13.7 | `sys.version` |
| PyTorch Version | 2.14.0+cpu | `torch.__version__` |
| torchvision Version | 0.29.0+cpu | `torchvision.__version__` |
| OpenCV | NOT INSTALLED | pip list (not used in training) |
| GPU | None — CPU-only training | `torch.cuda.is_available() = False` |
| CPU | Intel64 Family 6 Model 140 Step 2 (GenuineIntel) | `platform.processor()` |
| GPU Model | N/A | |
| RAM | NOT VERIFIED — DO NOT INSERT | |

### Model Architecture

| Parameter | Value | Source |
|---|---|---|
| Architecture | ConvNeXt-Tiny | checkpoint `experiment_name` |
| Pretrained Init | ImageNet (ConvNeXt_Tiny_Weights.IMAGENET1K_V1) | `ml/models/convnext.py` line 55 |
| SCIN Weights | NOT AVAILABLE (`models/scin_pretrained.pth` absent) | `final_project_audit.md` §8 |
| Parameters | 27,823,973 | computed via `sum(p.numel())` |
| Output Classes | 5 | checkpoint state dict `head.4.weight` shape [5, 768] |
| Input Size | 224 × 224 px | `ml/preprocessing/transforms.py` `INPUT_SIZE = 224` |
| Classifier Head | AdaptiveAvgPool2d → Flatten → LayerNorm(768) → Dropout(0.5) → Linear(768,5) | `ml/models/convnext.py` |

### Training Hyperparameters (Experiment 2 — Final Model)

| Parameter | Value | Source |
|---|---|---|
| Optimizer | AdamW | checkpoint `config.optimizer = "adamw"` |
| Learning Rate | 0.0001 (1e-4) | checkpoint `config.learning_rate` |
| Batch Size | 16 | checkpoint `config.batch_size` |
| Max Epochs | 30 | checkpoint `config.epochs` |
| Actual Epochs Run | 14 (early stop triggered) | training log 2026-09-13 |
| Best Epoch | 9 | checkpoint `epoch = 9` |
| LR Scheduler | CosineAnnealingLR | checkpoint `config.scheduler = "cosine"` |
| Weight Decay | 0.01 | checkpoint `config.weight_decay` |
| Dropout | 0.5 | checkpoint config + `config.yaml model.dropout` |
| Early Stopping Patience | 10 epochs | checkpoint `config.early_stopping_patience` |
| Random Seed | 42 | checkpoint `config.seed` |
| num_workers | 4 (in checkpoint; 0 for Windows recommended) | checkpoint config |
| Class-Weighted Loss | YES — CrossEntropyLoss with inverse-frequency weights | checkpoint `use_class_weights = True` |

### Augmentation Pipeline (Training)

| Transform | Parameters | Source |
|---|---|---|
| RandomResizedCrop | size=224, scale=(0.8, 1.0) | `ml/preprocessing/transforms.py` |
| RandomHorizontalFlip | p=0.5 | `ml/preprocessing/transforms.py` |
| RandomRotation | degrees=30 (±30°) | `ml/preprocessing/transforms.py` |
| ColorJitter | brightness=0.2, contrast=0.2, saturation=0.1, hue=0.05 | `ml/preprocessing/transforms.py` |
| Normalize | mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225] | `ml/preprocessing/transforms.py` (ImageNet) |

### Validation / Test Preprocessing (No Augmentation)

| Transform | Parameters |
|---|---|
| Resize | (256, 256) — `int(224 × 1.14)` |
| CenterCrop | 224 |
| Normalize | ImageNet mean/std |

---

## Table III — Final Model Performance

**Source:** `experiments/insect_bite/exp2_metrics.json`,  
`experiments/final_model_comparison.json` (standardized `evaluate_test.py` pipeline)  
**Test set:** 127 images, held-out, identical across all experiments.

### Overall Metrics (Final Selected Model — Experiment 2)

| Metric | Value |
|---|---|
| Test Accuracy | **86.61%** (0.8661417…) |
| Macro Precision | **86.27%** (0.8626895…) |
| Macro Recall | **86.50%** (0.8649525…) |
| Macro F1 | **86.36%** (0.8635570…) |
| Weighted Precision | 86.73% |
| Weighted Recall | 86.61% |
| Weighted F1 | 86.65% |
| Misclassified | 17 / 127 images |
| Best Validation Accuracy | 82.64% (epoch 9) |

⚠ **DO NOT USE 80.95%** — that was from an earlier experiment, not the final model.  
⚠ **DO NOT USE 91.4% / Macro F1 0.89** — those are from the Stitch design mockup, not real.

### Per-Class Performance

| Class | Precision | Recall | F1-Score | Support |
|---|---:|---:|---:|---:|
| ants      | 81.82% | 81.82% | **81.82%** | 22 |
| bed_bugs  | 88.89% | 85.71% | **87.27%** | 28 |
| chiggers  | 76.00% | 79.17% | **77.55%** | 24 |
| mosquitos | 91.30% | 95.45% | **93.33%** | 22 |
| ticks     | 93.33% | 90.32% | **91.80%** | 31 |
| **Macro** | **86.27%** | **86.50%** | **86.36%** | 127 |

### Confusion Matrix (Rows=Actual, Cols=Predicted)

|           | ants | bed_bugs | chiggers | mosquitos | ticks |
|-----------|-----:|--------:|---------:|----------:|------:|
| ants      |  18  |    0     |     2    |     1     |   1   |
| bed_bugs  |   1  |   24     |     3    |     0     |   0   |
| chiggers  |   3  |    2     |    19    |     0     |   0   |
| mosquitos |   0  |    0     |     0    |    21     |   1   |
| ticks     |   0  |    1     |     1    |     1     |  28   |

### Experiment Comparison Table

| Metric | Baseline (3 ep) | Exp 1 (Extended) | **Exp 2 (Aug+Reg)** | Exp 3 (EffNetV2) |
|---|---|---|---|---|
| Test Accuracy | 81.89% | 85.83% | **86.61%** | 84.25% |
| Macro F1 | 81.22% | 85.51% | **86.36%** | 83.86% |
| Macro Precision | 82.82% | 85.79% | **86.27%** | 84.64% |
| Macro Recall | 81.15% | 85.81% | **86.50%** | 83.80% |
| Best Val Acc | 78.51% | 81.82% | **82.64%** | 83.47% |
| Best Epoch | 3 | 7 | **9** | 6 |
| Parameters | 27.8M | 27.8M | **27.8M** | 20.2M |
| Misclassified | 23/127 | 18/127 | **17/127** | 20/127 |

---

## Class Weighting (Section IV-D)

**Was class weighting used?** YES — confirmed in checkpoint metadata.  
**Source:** `models/insect_bite/convnext_tiny_aug_reg_best.pth`, key `use_class_weights = True`  
**Formula:** `w_c = N / (n_classes × count_c)` where N=total train images, n_classes=5

| Class | Train Count | Weight w_c |
|---|---:|---:|
| ants      |  98 | **1.165306** |
| bed_bugs  | 125 | **0.913600** |
| chiggers  | 112 | **1.019643** |
| mosquitos |  95 | **1.202105** |
| ticks     | 141 | **0.809929** |

**Applied to:** `torch.nn.CrossEntropyLoss(weight=class_weights_tensor)`  
**Source file:** `ml/preprocessing/dataset.py` → `get_class_weights_tensor()`  
**Used in Exp 2?** YES — `use_class_weights=True` in checkpoint config.

---

## Metadata Re-Ranking (Section IV-G)

**Status: IMPLEMENTED IN CODE — NOT FUNCTIONALLY ACTIVE IN PRACTICE**

The `MetadataReranker` class is implemented in `ml/metadata/reranker.py` and is  
initialized at startup by `ModelService`. However:

1. **Frontend does not expose metadata fields.** The React DetectionPage sends only the image.  
   No user-facing form for age_group, body_region, environment, etc. exists.

2. **Class name mismatch in rules.** The reranker rules reference singular forms  
   (`"mosquito"`, `"tick"`, `"bed_bug"`) but the actual class names are plural  
   (`"mosquitos"`, `"ticks"`, `"bed_bugs"`). Therefore no rules ever fire even if  
   metadata were provided.

3. **No test was conducted using metadata.** Test set evaluation (127 images) used  
   `metadata_dict=None` in all runs.

**Metadata fields defined (API schema):**
- `age_group`: "child" | "adult" | "elderly"
- `time_since_bite`: hours (float, 0–720)
- `body_region`: "arm" | "leg" | "torso" | "face" | "hand" | "foot" | "neck" | "other"
- `itching_level`: 0–10
- `swelling_level`: 0–10
- `redness_level`: 0–10
- `pain_level`: 0–10
- `environment`: "outdoor_forest" | "outdoor_garden" | "indoor" | "water_area" | "urban" | "other"
- `allergic_history`: bool

**Correct statement for Section IV-G:**  
> "A rule-based metadata re-ranking module was designed and implemented as a post-processing  
> layer. The module accepts nine optional contextual fields and applies inverse-confidence-  
> scaled score adjustments (max ±0.15) to the calibrated probabilities. However, metadata  
> collection was not implemented in the frontend, and a class-name mapping bug prevents  
> rules from firing. Consequently, metadata re-ranking was not applied in any experiment  
> or evaluation, and all reported results reflect image-only classification."

---

## Privacy and Security Audit (Section V)

| Feature | Status | Evidence |
|---|---|---|
| Input file validation (extension + magic bytes + PIL verify) | **IMPLEMENTED** | `backend/app/utils/file_validator.py` |
| Filename sanitisation (UUID replacement) | **IMPLEMENTED** | `sanitise_filename()` in file_validator.py |
| Temp file deletion after processing | **IMPLEMENTED** | `delete_temp_file()` in predict.py `finally` block |
| File size limit (10 MB) | **IMPLEMENTED** | `MAX_SIZE_BYTES = 10 * 1024 * 1024` |
| CORS configuration | **IMPLEMENTED** | `CORSMiddleware` in main.py, origins from settings |
| Environment-variable secrets (SECRET_KEY, DB URL) | **IMPLEMENTED** | `backend/app/config.py` via `.env` |
| SQL injection protection (ORM parameterized queries) | **IMPLEMENTED** | SQLAlchemy ORM; no raw SQL strings |
| Input validation (Pydantic schemas) | **IMPLEMENTED** | All API inputs via Pydantic models |
| Dashboard admin key (production gate) | **IMPLEMENTED** | `X-Admin-Key` header check in `dashboard.py` |
| Authentication / Authorization | **NOT IMPLEMENTED** | No JWT, OAuth2, or user auth system |
| Password hashing | **NOT IMPLEMENTED** | No user accounts exist |
| Encryption at rest | **NOT IMPLEMENTED** | SQLite file unencrypted |
| HTTPS / TLS | **NOT IMPLEMENTED** | Development server only (HTTP) |
| Rate limiting | **NOT IMPLEMENTED** | No throttle middleware |
| Database isolation / multi-tenant | **NOT IMPLEMENTED** | Single shared SQLite file |
| User image stored permanently | **NOT APPLICABLE** | Images deleted after inference (by design) |

**Summary for paper:** The application implements defensive input validation, filename  
sanitization, environment-variable secret management, ORM-based query parameterization,  
and CORS control. Authentication, HTTPS, encryption at rest, and rate limiting are  
not implemented in the current research prototype.

---

## Experiment 2 Full Training History (for Fig. 2)

**Source:** `logs/training.log` — Run timestamp: 2026-09-13 13:59:55 → 15:33:47

| Epoch | Train Loss | Train Acc | Val Loss | Val Acc |
|------:|-----------:|----------:|---------:|--------:|
| 1 | 1.3318 | 43.43% | 0.9264 | 65.29% |
| 2 | 0.8832 | 66.73% | 0.6998 | 75.21% |
| 3 | 0.6925 | 71.28% | 0.6153 | 76.03% |
| 4 | 0.5301 | 80.04% | 0.5979 | 78.51% |
| 5 | 0.3585 | 85.81% | 0.6268 | 78.51% |
| 6 | 0.3340 | 87.74% | 0.6349 | 80.17% |
| 7 | 0.2642 | 91.94% | 0.6867 | 77.69% |
| 8 | 0.1870 | 92.64% | 0.6724 | 80.17% |
| **9** | **0.1795** | **92.99%** | **0.6623** | **82.64% ← BEST** |
| 10 | 0.1467 | 95.10% | 0.7119 | 78.51% |
| 11 | 0.1556 | 95.45% | 0.7990 | 78.51% |
| 12 | 0.1066 | 96.67% | 0.8440 | 79.34% |
| 13 | 0.0859 | 97.37% | 0.7923 | 79.34% |
| 14 | 0.0712 | 98.25% | 0.9359 | 76.86% |

Early stopping triggered at epoch 14. Best checkpoint: epoch 9 (val_acc=82.64%).

---

## Figure Files

| Figure | Filename | Dimensions | Size | Status |
|---|---|---|---|---|
| Fig. 1 — System Architecture | `fig1_system_architecture.png` | 2399 × 3335 px | 410 KB | ✓ GENERATED |
| Fig. 2 — Training/Validation Curves | `fig2_training_validation_curves.png` | 2973 × 1471 px | 305 KB | ✓ GENERATED |
| Fig. 3 — Grad-CAM Visualizations | `fig3_gradcam_examples.png` | 2594 × 4045 px | 2060 KB | ✓ GENERATED |

All figures saved in project root: `c:\Users\rohit\Desktop\projects\insect bite\`

**Fig. 3 Prediction Results (actual inference on real test images):**
| True Class | Predicted | Confidence | Correct? |
|---|---|---|---|
| ants | mosquitos | 58.3% | ✗ (hard case — `antsimage107.jpg`) |
| bed_bugs | bed_bugs | 99.0% | ✓ |
| chiggers | ants | 96.4% | ✗ (typical chigger/ant confusion) |
| mosquitos | mosquitos | 99.9% | ✓ |
| ticks | ticks | 99.7% | ✓ |

Note: The two misclassifications in Fig. 3 are real model errors, not errors in the figure generation.  
They are valid to include — they demonstrate the model's known failure cases (chiggers ↔ ants confusion).

---

## Values That Could NOT Be Verified

| Item | Status | Reason |
|---|---|---|
| RAM (system memory) | NOT VERIFIED | Not extractable from venv environment |
| Exact CPU model name (marketing name) | PARTIAL | `Intel64 Family 6 Model 140 Step 2` = Intel Core 11th gen (Tiger/Alder Lake) — exact model not confirmed |
| GPU model | N/A | CUDA not available; CPU-only |
| OpenCV version | N/A | Not installed in venv |
| Total training time for Exp 2 | 5,632s (~94 min) | From training log |
| Temperature scaler file | ABSENT | `models/temperature_scaler.pth` does not exist; uncalibrated softmax used |
| SCIN pretrained weights | ABSENT | `models/scin_pretrained.pth` does not exist |
| Metadata re-ranking test results | NOT VERIFIED | Never tested; frontend does not expose metadata |

---

## Section Readiness Summary

| Section | Status | Notes |
|---|---|---|
| Table I (Dataset Distribution) | **READY** | Use 571/121/127 totals; footnote 7 excluded files |
| Table II (Experimental Config) | **READY** | RAM = NOT VERIFIED; all other params verified |
| Table III (Performance) | **READY** | Use 86.61% accuracy; remove any 80.95% references |
| Section IV-D (Class Weighting) | **READY** | 5 exact weights provided above |
| Section IV-G (Metadata Re-ranking) | **NEEDS CORRECTION** | Must state: designed but not functionally active; see corrected text above |
| Section V (Privacy/Security) | **READY** | Partial — no auth, HTTPS, or rate limiting |
| Section VI (Limitations) | **READY** | 7 excluded images, CPU-only, small dataset, chiggers weakness, no SCIN weights |
| Fig. 1 (Architecture) | **GENERATED** | Shows SQLite (not PostgreSQL — PostgreSQL not available) |
| Fig. 2 (Training Curves) | **GENERATED** | Real values from training log |
| Fig. 3 (Grad-CAM) | **GENERATED** | Real inference on real test images; 2 misclassifications shown |
