import argparse
import json
import logging
from pathlib import Path

import torch
from torch.utils.data import DataLoader
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import sys
import os

PROJECT_ROOT = Path(__file__).resolve().parents[0]
sys.path.insert(0, str(PROJECT_ROOT))

from ml.preprocessing.dataset import get_dataloaders
from ml.models.convnext import load_trained_model, ConvNeXtTinyClassifier
from ml.models.efficientnet import EfficientNetV2SClassifier

def _load_model(model_path: str, arch: str, num_classes: int, device: torch.device):
    """Load either ConvNeXt-Tiny or EfficientNetV2-S from a checkpoint."""
    p = Path(model_path)
    if not p.exists():
        raise FileNotFoundError(f"Checkpoint not found: {model_path}")
    if arch == "convnext":
        return load_trained_model(model_path, num_classes=num_classes, device=device)
    elif arch == "efficientnet":
        checkpoint = torch.load(p, map_location=device)
        model = EfficientNetV2SClassifier(num_classes=num_classes, dropout=0.5, pretrained=False)
        state = checkpoint.get("model_state_dict", checkpoint)
        model.load_state_dict(state)
        model.to(device)
        model.eval()
        print(f"EfficientNetV2-S checkpoint loaded from epoch {checkpoint.get('epoch', '?')} "
              f"(val_acc={checkpoint.get('val_acc', float('nan')):.4f})")
        return model
    else:
        raise ValueError(f"Unknown arch '{arch}'. Choose 'convnext' or 'efficientnet'.")

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_path", type=str, default=r"C:\Users\rohit\Desktop\projects\insect bite\models\convnext_tiny_weighted_best.pth")
    parser.add_argument("--metrics_out", type=str, default="models/insect_bite/metrics.json")
    parser.add_argument("--report_out", type=str, default="models/insect_bite/classification_report.txt")
    parser.add_argument("--cm_out", type=str, default="models/insect_bite/confusion_matrix.png")
    parser.add_argument("--arch", type=str, default="convnext", choices=["convnext", "efficientnet"],
                        help="Architecture of the checkpoint to load")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Evaluation Device: {device}")

    dataset_root = r"C:\Users\rohit\Desktop\projects\insect bite\datasets\insect_bite\processed"
    _, _, test_loader, full_train = get_dataloaders(
        dataset_root=dataset_root,
        batch_size=16,
        num_workers=0
    )

    class_names = full_train.classes
    num_classes = len(class_names)
    print(f"Classes ({num_classes}): {class_names}")

    model_path = args.model_path
    try:
        model = _load_model(model_path, args.arch, num_classes=num_classes, device=device)
    except FileNotFoundError:
        print("Model file not found. Did training complete successfully?")
        return

    model.eval()
    all_preds = []
    all_labels = []

    print("Running inference on test set...")
    with torch.no_grad():
        for images, labels in test_loader:
            images = images.to(device)
            logits = model(images)
            preds = logits.argmax(dim=1).cpu().numpy()
            all_preds.extend(preds)
            all_labels.extend(labels.numpy())

    # Metrics
    acc = accuracy_score(all_labels, all_preds)
    print(f"\nTest Accuracy: {acc:.4f}")
    
    report = classification_report(all_labels, all_preds, target_names=class_names, digits=4, zero_division=0)
    print("\nClassification Report:")
    print(report)

    report_dict = classification_report(all_labels, all_preds, target_names=class_names, output_dict=True, zero_division=0)

    # Confusion Matrix
    cm = confusion_matrix(all_labels, all_preds)
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=class_names, yticklabels=class_names)
    plt.xlabel('Predicted')
    plt.ylabel('Actual')
    plt.title('Confusion Matrix on Test Set')
    plt.tight_layout()
    cm_path = args.cm_out
    os.makedirs(os.path.dirname(cm_path), exist_ok=True)
    plt.savefig(cm_path)
    print(f"Confusion matrix saved to {cm_path}")
    
    # Save results
    results = {
        "test_accuracy": acc,
        "classification_report": report_dict,
        "confusion_matrix": cm.tolist()
    }
    with open(args.metrics_out, "w") as f:
        json.dump(results, f, indent=4)
        
    with open(args.report_out, "w") as f:
        f.write(report)

    # Error analysis
    print("\nError Analysis Sample (first 5 misclassifications):")
    errors = 0
    for i, (p, a) in enumerate(zip(all_preds, all_labels)):
        if p != a:
            errors += 1
            if errors <= 5:
                # We can trace back to the image file
                path, _ = test_loader.dataset.samples[i]
                print(f"  Image: {os.path.basename(path)}")
                print(f"  Actual: {class_names[a]} | Predicted: {class_names[p]}")
    
    print(f"Total misclassifications: {errors} / {len(all_labels)}")
    print("\nEvaluation Complete.")

if __name__ == "__main__":
    main()
