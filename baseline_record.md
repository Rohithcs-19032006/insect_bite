# Baseline Experiment Record

## A. Dataset Summary
- **Number of classes:** 5
- **Class names:** ants, bed_bugs, chiggers, mosquitos, ticks
- **Train/validation/test split sizes:** Train: 571 | Validation: 121 | Test: 127
- **Total images:** 819
- **Image resolution:** 224x224 (resized for ConvNeXt-Tiny)

## B. Training Configuration
- **Model:** ConvNeXt-Tiny
- **Pretrained initialization:** ImageNet
- **Optimizer:** AdamW
- **Learning rate:** 0.0001
- **Scheduler:** CosineAnnealingLR
- **Batch size:** 16
- **Epochs:** 3
- **Random seed:** 42
- **Device:** CPU

## C. Final Performance
- **Test accuracy:** 81.89%
- **Precision (weighted):** 83.13%
- **Recall (weighted):** 81.89%
- **F1-score (weighted):** 81.81%

### Per-Class Metrics
| Class | Precision | Recall | F1-score |
|---|---|---|---|
| ants | 0.6786 | 0.8636 | 0.7600 |
| bed_bugs | 0.7812 | 0.8929 | 0.8333 |
| chiggers | 0.8333 | 0.6250 | 0.7143 |
| mosquitos | 0.9444 | 0.7727 | 0.8500 |
| ticks | 0.9032 | 0.9032 | 0.9032 |

### Confusion Matrix
*(Rows = Actual, Columns = Predicted)*
| | ants | bed_bugs | chiggers | mosquitos | ticks |
|---|---|---|---|---|---|
| **ants** | 19 | 1 | 1 | 0 | 1 |
| **bed_bugs** | 1 | 25 | 2 | 0 | 0 |
| **chiggers** | 6 | 3 | 15 | 0 | 0 |
| **mosquitos** | 2 | 1 | 0 | 17 | 2 |
| **ticks** | 0 | 2 | 0 | 1 | 28 |

## D. Error Analysis
- **Best-performing class:** `ticks` (F1: 0.9032)
- **Worst-performing class:** `chiggers` (F1: 0.7143)
- **Most common confusion pairs:** 
  - `chiggers` misclassified as `ants` (6 times)
  - `chiggers` misclassified as `bed_bugs` (3 times)
- **Number of incorrect predictions:** 23 out of 127
- **Possible visual reasons for confusion:** Ants, bed bugs, and chiggers frequently manifest as small, clustered, inflamed red bumps on the skin. Without sufficient training epochs, the model relies on broader textural features rather than learning the subtle geometric layout (e.g., bed bugs often follow a distinct zigzag/line pattern, whereas chigger bites cluster heavily around tight clothing lines). 

## E. Research Limitation
**WARNING:** This represents a 3-epoch baseline constructed specifically to verify the end-to-end functionality of the dataset, training loop, and inference pipeline on a CPU. It should NOT be presented as a fully optimized, final, or production-ready model. Convergence was not reached.

## F. Improvement Plan

### 1. Extended Training Epochs
- **What would change:** Increase epochs from 3 to 30-50.
- **Why it may help:** The model was still actively learning (loss decreasing) at epoch 3. Convergence requires more parameter updates.
- **Metric to compare:** Validation/Test Accuracy and Loss curves.
- **Improvement criterion:** Higher test accuracy without a severe divergence between training and validation loss (which would indicate overfitting).

### 2. SCIN / Medical Weights Initialization
- **What would change:** Load weights pre-trained on dermatology datasets (e.g., SCIN) instead of generic ImageNet weights.
- **Why it may help:** ImageNet teaches the model about dogs and cars; dermatology weights teach the model about skin lesions, pigmentation, and inflammation, providing a massively superior starting point.
- **Metric to compare:** Test F1-score across all classes.
- **Improvement criterion:** Reaching the baseline 81.89% accuracy in fewer epochs, or achieving >90% accuracy overall.

### 3. Progressive Image Augmentation
- **What would change:** Introduce moderate targeted augmentations (e.g., dynamic cropping, focal loss, or mild CutMix) specifically tailored to preserving bite clusters.
- **Why it may help:** The dataset is small (~800 images). Augmentation prevents overfitting by synthetically expanding the variety of skin tones and bite placements.
- **Metric to compare:** Validation loss stability.
- **Improvement criterion:** Narrowing the gap between training accuracy and validation accuracy at higher epochs.

### 4. EfficientNetV2 Baseline Comparison
- **What would change:** Run the identical 3-epoch (or full) pipeline using the `EfficientNetV2-S` architecture defined in the codebase.
- **Why it may help:** Validates whether ConvNeXt-Tiny's architecture is actually optimal for this specific dataset scale. 
- **Metric to compare:** Test accuracy, inference speed, and parameter efficiency.
- **Improvement criterion:** EfficientNet yielding a higher F1-score than ConvNeXt under identical hyperparameter conditions.
