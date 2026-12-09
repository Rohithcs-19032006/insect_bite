import os
import sys
import hashlib
from collections import defaultdict
from pathlib import Path

# Add project root to path
sys.path.insert(0, os.path.abspath('.'))

import torch
from ml.preprocessing.dataset import validate_dataset, BugBiteDataset, get_dataloaders
from ml.models.convnext import build_convnext

target_root = r"C:\Users\rohit\Desktop\projects\insect bite\datasets\insect_bite\processed"

print("\n--- 1. VERIFY THE PREPARED DATASET ---")
splits = ['train', 'validation', 'test']
classes = ['ants', 'bed_bugs', 'chiggers', 'mosquitos', 'ticks']

counts = {split: {c: 0 for c in classes} for split in splits}

for split in splits:
    for c in classes:
        dir_path = os.path.join(target_root, split, c)
        if os.path.exists(dir_path):
            counts[split][c] = len(os.listdir(dir_path))

print(f"{'Class':<12} {'Train':<8} {'Validation':<12} {'Test':<8} {'Total':<8}")
print("-" * 50)
for c in classes:
    tr = counts['train'][c]
    va = counts['validation'][c]
    te = counts['test'][c]
    tot = tr + va + te
    print(f"{c:<12} {tr:<8} {va:<12} {te:<8} {tot:<8}")

print("\n--- 2. CHECK FOR DATA LEAKAGE AGAIN ---")
file_hashes = defaultdict(list)
for split in splits:
    for c in classes:
        dir_path = os.path.join(target_root, split, c)
        if os.path.exists(dir_path):
            for f in os.listdir(dir_path):
                filepath = os.path.join(dir_path, f)
                with open(filepath, "rb") as file_obj:
                    file_hash = hashlib.md5(file_obj.read()).hexdigest()
                file_hashes[file_hash].append(split)

cross_split_duplicates = 0
for h, split_list in file_hashes.items():
    if len(set(split_list)) > 1:
        cross_split_duplicates += 1

print(f"Cross-split duplicate groups: {cross_split_duplicates}")
print(f"Status: {'PASS' if cross_split_duplicates == 0 else 'FAIL'}")

print("\n--- 4. VERIFY CLASS DEFINITIONS ---")
try:
    ds = BugBiteDataset(os.path.join(target_root, 'train'))
    for i, c in ds.idx_to_class.items():
        print(f"{i} = {c}")
except Exception as e:
    print(f"Error loading class definitions: {e}")

print("\n--- 8. CREATE A DATASET PRE-FLIGHT CHECK ---")
try:
    validate_dataset(target_root)
    print("Pre-flight check: PASS")
except Exception as e:
    print(f"Pre-flight check: FAIL - {e}")

print("\n--- 9. TEST ONLY — DO NOT FULL TRAIN ---")
try:
    train_loader, val_loader, test_loader, full_train = get_dataloaders(target_root, batch_size=4)
    print("DataLoader initialization: PASS")
    
    # Get a batch
    images, labels = next(iter(train_loader))
    print(f"Batch shape: {images.shape}")
    print(f"Labels shape: {labels.shape}")
    
    # Initialize model
    model = build_convnext(num_classes=5)
    model.eval()
    
    with torch.no_grad():
        outputs = model(images)
    
    print(f"Model output shape: {outputs.shape}")
    
    criterion = torch.nn.CrossEntropyLoss()
    loss = criterion(outputs, labels)
    print(f"Initial Loss calculation: PASS (Loss: {loss.item():.4f})")
    
except Exception as e:
    print(f"Test failure: {e}")
    import traceback
    traceback.print_exc()

print("\n--- 10. CHECK CLASS WEIGHTS / IMBALANCE ---")
if 'full_train' in locals():
    weights = full_train.get_class_weights_tensor()
    print("Class weights based on training set:")
    for i, w in enumerate(weights):
        print(f"{full_train.idx_to_class[i]}: {w:.4f}")
