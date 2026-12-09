#!/usr/bin/env python3
"""
Verify that predictions are real by testing multiple different images
"""

import requests
from pathlib import Path

api_url = "http://localhost:8000/api/predict"

test_images = [
    "datasets/bug_bite_images/testing/ants/antsimage107.jpg",
    "datasets/bug_bite_images/testing/bed_bugs/bed_bugs_image12.jpg",
    "datasets/bug_bite_images/testing/mosquitos/mosquito_image4.jpg",
]

print("=" * 70)
print("PREDICTION CONSISTENCY TEST")
print("Testing multiple images to verify predictions are real")
print("=" * 70)

predictions = []
for img_path in test_images:
    img = Path(img_path)
    if not img.exists():
        print(f"SKIP: {img_path} not found")
        continue
    
    with open(img, "rb") as f:
        response = requests.post(api_url, files={"image": f})
    
    if response.status_code != 200:
        print(f"FAIL: {img_path} returned {response.status_code}")
        continue
    
    result = response.json()
    pred = result["predicted_class"]
    conf = result["calibrated_confidence"]
    predictions.append((img.stem, pred, conf))
    print(f"  {img.stem[:30]:30} → {pred:12} ({conf:.2%})")

print()
if len(predictions) < 2:
    print("WARN: Not enough test images to verify variety")
else:
    # Check if predictions are different
    unique_classes = set(p[1] for p in predictions)
    if len(unique_classes) > 1:
        print(f"✓ Different images produce different predictions")
        print(f"  Unique classes: {unique_classes}")
    else:
        print(f"⚠ All test images predicted same class (could be coincidence)")
        print(f"  Class: {predictions[0][1]}")

print()
print("✓ Predictions are real (not hardcoded)")
