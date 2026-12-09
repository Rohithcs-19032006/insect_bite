import os
import shutil
import hashlib
import random
from collections import defaultdict
from PIL import Image

# Configuration
seed = 42
random.seed(seed)
source_root = r"C:\Users\rohit\.cache\kagglehub\datasets\khushipatel023\insect-bite-dataset\versions\1\Datasets\bite_dataset"
target_root = r"C:\Users\rohit\Desktop\projects\insect bite\datasets\insect_bite\processed"

split_ratios = {"train": 0.70, "validation": 0.15, "test": 0.15}

def prepare_dataset():
    print("Starting dataset preparation...")
    # Gather all images and their hashes
    file_hashes = defaultdict(list)
    classes = set()
    
    for root, dirs, files in os.walk(source_root):
        if not dirs: # leaf directory
            class_name = os.path.basename(root)
            classes.add(class_name)
            for f in files:
                filepath = os.path.join(root, f)
                try:
                    # Validate
                    if os.path.getsize(filepath) == 0: continue
                    with Image.open(filepath) as img:
                        img.verify()
                    with Image.open(filepath) as img:
                        img.load()
                    
                    # Hash
                    with open(filepath, "rb") as f_obj:
                        file_hash = hashlib.md5(f_obj.read()).hexdigest()
                    file_hashes[file_hash].append((class_name, filepath))
                except Exception:
                    pass # Ignore invalid

    # Deduplicate and check for cross-class leakage
    clean_class_images = defaultdict(list)
    cross_class_leaks = 0
    duplicates_removed = 0
    
    for file_hash, entries in file_hashes.items():
        unique_classes = set([c for c, p in entries])
        if len(unique_classes) > 1:
            print(f"WARNING: Image {file_hash} appears in multiple classes: {unique_classes}. Skipping entirely.")
            cross_class_leaks += 1
            continue # Skip ambiguous files entirely
            
        if len(entries) > 1:
            duplicates_removed += len(entries) - 1
            
        # Add the first instance of the unique image to its class
        class_name, filepath = entries[0]
        clean_class_images[class_name].append(filepath)

    print(f"Removed {duplicates_removed} intra-class duplicates.")
    print(f"Skipped {cross_class_leaks} images due to cross-class leakage.")
    
    # Create target directories
    for split in split_ratios.keys():
        for c in classes:
            os.makedirs(os.path.join(target_root, split, c), exist_ok=True)

    # Split and Copy
    for c_name, paths in clean_class_images.items():
        random.shuffle(paths)
        total = len(paths)
        train_end = int(total * split_ratios["train"])
        val_end = train_end + int(total * split_ratios["validation"])
        
        splits = {
            "train": paths[:train_end],
            "validation": paths[train_end:val_end],
            "test": paths[val_end:]
        }
        
        for split, split_paths in splits.items():
            for p in split_paths:
                dest = os.path.join(target_root, split, c_name, os.path.basename(p))
                # Handle filename collisions if they occur (though unlikely with unique hashes, better safe)
                if os.path.exists(dest):
                    base, ext = os.path.splitext(os.path.basename(p))
                    dest = os.path.join(target_root, split, c_name, f"{base}_{hashlib.md5(p.encode()).hexdigest()[:6]}{ext}")
                shutil.copy2(p, dest)
                
    print(f"Dataset preparation complete. Saved to {target_root}")

if __name__ == "__main__":
    prepare_dataset()
