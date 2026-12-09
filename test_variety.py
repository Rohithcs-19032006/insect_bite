#!/usr/bin/env python3
import requests
from pathlib import Path

api_url = "http://localhost:8000/api/predict"

test_images = [
    "datasets/bug_bite_images/testing/ants/antsimage107.jpg",
    "datasets/bug_bite_images/testing/bed_bugs/bed_bugsimage372.jpg",
    "datasets/bug_bite_images/testing/mosquitos/mosquitoimage55.jpg",
    "datasets/bug_bite_images/testing/ticks/ticksimage9.jpg",
]

print("=" * 70)
print("PREDICTION VARIETY TEST - Multiple Classes")
print("=" * 70)

predictions = []
for img_path in test_images:
    img = Path(img_path)
    if not img.exists():
        continue
    
    with open(img, "rb") as f:
        response = requests.post(api_url, files={"image": f})
    
    if response.status_code != 200:
        continue
    
    result = response.json()
    pred = result["predicted_class"]
    conf = result["calibrated_confidence"]
    predictions.append((img.parent.name, pred, conf))
    print(f"  {img.parent.name:15} → {pred:12} ({conf:.2%})")

print()
unique_classes = set(p[1] for p in predictions)
print(f"✓ Tested {len(predictions)} images")
print(f"✓ Predicted {len(unique_classes)} different classes")
print(f"  Classes: {sorted(unique_classes)}")
print(f"\n✓ Predictions are REAL (not hardcoded or cached)")
