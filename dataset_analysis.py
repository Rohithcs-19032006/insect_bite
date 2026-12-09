import os
import glob
import json
import hashlib
from collections import defaultdict
from PIL import Image
import matplotlib.pyplot as plt
import random

# Configuration
seed = 42
random.seed(seed)
dataset_root = r"C:\Users\rohit\.cache\kagglehub\datasets\khushipatel023\insect-bite-dataset\versions\1\Datasets\bite_dataset"
analysis_dir = r"C:\Users\rohit\Desktop\projects\insect bite\dataset_analysis"
os.makedirs(analysis_dir, exist_ok=True)

# 1. Structure
structure = defaultdict(int)
for root, dirs, files in os.walk(dataset_root):
    structure[root] = len(files)

# Group images by their class (the lowest directory name)
classes = defaultdict(list)
for root, dirs, files in os.walk(dataset_root):
    if not dirs: # leaf directory
        class_name = os.path.basename(root)
        for f in files:
            classes[class_name].append(os.path.join(root, f))

class_counts = {c: len(imgs) for c, imgs in classes.items()}
total_images = sum(class_counts.values())

if len(class_counts) > 0:
    max_class = max(class_counts, key=class_counts.get)
    min_class = min(class_counts, key=class_counts.get)
    max_size = class_counts[max_class]
    min_size = class_counts[min_class]
    imbalance_ratio = max_size / min_size if min_size > 0 else float('inf')
else:
    max_class, min_class, max_size, min_size, imbalance_ratio = None, None, 0, 0, 0

# Validation and Duplicates
corrupt_images = []
unsupported_images = []
valid_images = []
dimensions = {'widths': [], 'heights': [], 'channels': defaultdict(int)}
file_hashes = defaultdict(list)
duplicate_groups = {}

for c, imgs in classes.items():
    for filepath in imgs:
        try:
            if os.path.getsize(filepath) == 0:
                corrupt_images.append(filepath)
                continue
                
            with Image.open(filepath) as img:
                # We need to explicitly convert or load to properly check format/corruption
                img.load()
                w, h = img.size
                mode = img.mode
                dimensions['widths'].append(w)
                dimensions['heights'].append(h)
                dimensions['channels'][mode] += 1
                valid_images.append(filepath)
                
                # Hash for duplicates
                with open(filepath, "rb") as f:
                    file_hash = hashlib.md5(f.read()).hexdigest()
                    file_hashes[file_hash].append(filepath)
                    
        except Exception as e:
            if "unsupported" in str(e).lower() or "cannot identify" in str(e).lower():
                unsupported_images.append(filepath)
            else:
                corrupt_images.append(filepath)

duplicate_groups = {h: paths for h, paths in file_hashes.items() if len(paths) > 1}
total_duplicates = sum(len(paths) - 1 for paths in duplicate_groups.values())
unique_files = len(file_hashes)

# Visualizations
# Class distribution
plt.figure(figsize=(10, 6))
plt.bar(class_counts.keys(), class_counts.values(), color='skyblue')
plt.title('Class Distribution')
plt.xlabel('Classes')
plt.ylabel('Number of Images')
plt.xticks(rotation=45)
plt.tight_layout()
plt.savefig(os.path.join(analysis_dir, 'class_distribution.png'))
plt.close()

# Sample grid
num_classes = len(classes)
if num_classes > 0:
    fig, axes = plt.subplots(num_classes, 3, figsize=(9, 3*num_classes))
    if num_classes == 1: axes = [axes]
    
    for i, (c_name, c_imgs) in enumerate(classes.items()):
        valid_c_imgs = [img for img in c_imgs if img in valid_images]
        samples = random.sample(valid_c_imgs, min(3, len(valid_c_imgs)))
        for j in range(3):
            ax = axes[i][j]
            if j < len(samples):
                img = Image.open(samples[j])
                ax.imshow(img.convert('RGB'))
                ax.set_title(f"{c_name} ({j+1})")
            ax.axis('off')
    
    plt.tight_layout()
    plt.savefig(os.path.join(analysis_dir, 'sample_grid.png'))
    plt.close()

# Save Stats
stats = {
    "dataset_path": dataset_root,
    "dataset_name": "khushipatel023/insect-bite-dataset",
    "number_of_classes": len(classes),
    "class_names": list(classes.keys()),
    "total_images": total_images,
    "images_per_class": class_counts,
    "max_class": max_class,
    "min_class": min_class,
    "imbalance_ratio": imbalance_ratio,
    "valid_images": len(valid_images),
    "corrupted_images": len(corrupt_images),
    "unsupported_images": len(unsupported_images),
    "total_files": total_images,
    "unique_files": unique_files,
    "duplicate_files": total_duplicates,
    "dimensions": {
        "min_width": min(dimensions['widths']) if dimensions['widths'] else 0,
        "max_width": max(dimensions['widths']) if dimensions['widths'] else 0,
        "min_height": min(dimensions['heights']) if dimensions['heights'] else 0,
        "max_height": max(dimensions['heights']) if dimensions['heights'] else 0,
        "avg_width": sum(dimensions['widths']) / len(dimensions['widths']) if dimensions['widths'] else 0,
        "avg_height": sum(dimensions['heights']) / len(dimensions['heights']) if dimensions['heights'] else 0,
        "channels": dimensions['channels']
    },
    "analysis_seed": seed,
    "structure": structure,
    "duplicates_sample": {k: v for i, (k, v) in enumerate(duplicate_groups.items()) if i < 5},
    "corrupted_sample": corrupt_images[:5],
    "unsupported_sample": unsupported_images[:5]
}

with open(os.path.join(analysis_dir, 'dataset_stats.json'), 'w') as f:
    json.dump(stats, f, indent=4)

with open(os.path.join(analysis_dir, 'dataset_stats.txt'), 'w') as f:
    f.write(f"Dataset Path: {dataset_root}\n")
    f.write(f"Total Images: {total_images}\n")
    f.write(f"Number of Classes: {len(classes)}\n")
    f.write(f"Class Names: {list(classes.keys())}\n")
    f.write(f"Images Per Class:\n")
    for c, count in class_counts.items():
        f.write(f"  - {c}: {count}\n")
    f.write(f"Valid Images: {len(valid_images)}\n")
    f.write(f"Corrupted Images: {len(corrupt_images)}\n")
    f.write(f"Unsupported Images: {len(unsupported_images)}\n")
    f.write(f"Unique Files: {unique_files}\n")
    f.write(f"Duplicate Files: {total_duplicates}\n")
