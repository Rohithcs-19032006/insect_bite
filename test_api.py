#!/usr/bin/env python3
"""
Test the prediction API with a real test image
"""

import json
import requests
from pathlib import Path

# Use the first test image
test_image_path = Path("datasets/bug_bite_images/testing/ants/antsimage107.jpg")
api_url = "http://localhost:8000/api/predict"

if not test_image_path.exists():
    print(f"Error: Test image not found at {test_image_path}")
    exit(1)

print(f"Testing API with image: {test_image_path}")
print(f"API endpoint: {api_url}\n")

# Prepare request
with open(test_image_path, "rb") as f:
    files = {"image": f}
    data = {}
    
    # Make prediction request
    print("Sending request to POST /api/predict...")
    response = requests.post(api_url, files=files, data=data)

print(f"Status Code: {response.status_code}")
print(f"Response Headers: {dict(response.headers)}\n")

if response.status_code == 200:
    result = response.json()
    print("=" * 60)
    print("PREDICTION RESULT")
    print("=" * 60)
    print(f"Analysis ID: {result.get('analysis_id')}")
    print(f"Timestamp: {result.get('timestamp')}")
    print(f"Predicted Class: {result.get('predicted_class')}")
    print(f"Raw Confidence: {result.get('raw_confidence', 'N/A'):.4f}")
    print(f"Calibrated Confidence: {result.get('calibrated_confidence', 'N/A'):.4f}")
    print(f"Calibrated Percentage: {result.get('calibrated_percentage', 'N/A'):.2f}%")
    print(f"\nTop Predictions:")
    for i, pred in enumerate(result.get('top_predictions', [])[:5], 1):
        print(f"  {i}. {pred.get('class_name')} - {pred.get('probability', pred.get('calibrated_confidence', 0)):.4f}")
    print(f"\nGrad-CAM Available: {'Yes' if result.get('gradcam_image_b64') else 'No'}")
    print(f"Original Image Available: {'Yes' if result.get('original_image_b64') else 'No'}")
    print(f"Metadata Applied: {result.get('metadata_applied', False)}")
    print("=" * 60)
else:
    print(f"Error: {response.text}")
    exit(1)
