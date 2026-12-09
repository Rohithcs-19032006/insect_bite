"""
Live Demo — Insect Bite AI Classifier
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
AI classification research prototype.
NOT a clinical diagnostic tool.

Usage:
    python demo_live.py
    python demo_live.py --image path/to/image.jpg        # single image
    python demo_live.py --model_path models/insect_bite/convnext_tiny_aug_reg_best.pth
    python demo_live.py --arch efficientnet --model_path models/insect_bite/efficientnetv2_s_aug_reg_best.pth

Controls (webcam mode):
    q / ESC  — quit
    s        — save current frame to demo_capture.png
"""

import argparse
import sys
import os
from pathlib import Path

import torch
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT))

from ml.preprocessing.transforms import get_inference_transforms

DISCLAIMER = (
    "AI CLASSIFICATION RESULT — NOT A MEDICAL DIAGNOSIS\n"
    "For severe or allergic symptoms, seek professional medical attention."
)

CLASS_NAMES = ["ants", "bed_bugs", "chiggers", "mosquitos", "ticks"]


def load_model(model_path: str, arch: str, num_classes: int, device: torch.device):
    """Load ConvNeXt-Tiny or EfficientNetV2-S checkpoint."""
    p = Path(model_path)
    if not p.exists():
        raise FileNotFoundError(f"Checkpoint not found: {model_path}")

    if arch == "convnext":
        from ml.models.convnext import load_trained_model
        model = load_trained_model(model_path, num_classes=num_classes, device=device)
    elif arch == "efficientnet":
        from ml.models.efficientnet import EfficientNetV2SClassifier
        checkpoint = torch.load(p, map_location=device)
        model = EfficientNetV2SClassifier(num_classes=num_classes, dropout=0.5, pretrained=False)
        state = checkpoint.get("model_state_dict", checkpoint)
        model.load_state_dict(state)
        model.to(device)
        model.eval()
    else:
        raise ValueError(f"Unknown arch: {arch}")

    return model


@torch.no_grad()
def predict(model, pil_image: Image.Image, transforms, device: torch.device, class_names: list):
    """Run inference on a single PIL image. Returns (class_name, confidence, all_probs)."""
    tensor = transforms(pil_image).unsqueeze(0).to(device)
    logits = model(tensor)
    probs = torch.softmax(logits, dim=1).cpu().squeeze(0)
    top_idx = int(probs.argmax())
    return class_names[top_idx], float(probs[top_idx]), probs.tolist()


def print_result(class_name: str, confidence: float, all_probs: list, class_names: list):
    """Print a concise prediction result to the console."""
    print("\n" + "=" * 50)
    print(f"  Predicted Class  : {class_name.upper()}")
    print(f"  Model Confidence : {confidence * 100:.1f}%")
    print("-" * 50)
    print("  Top Predictions:")
    ranked = sorted(zip(all_probs, class_names), reverse=True)
    for prob, name in ranked:
        bar = "#" * int(prob * 30)
        print(f"    {name:<12} {prob*100:5.1f}%  {bar}")
    print("-" * 50)
    print(f"  NOTE: {DISCLAIMER[:52]}")
    print("=" * 50 + "\n")


def run_image_mode(model, transforms, device, class_names, image_path: str):
    """Predict on a single image file and exit."""
    try:
        img = Image.open(image_path).convert("RGB")
    except Exception as e:
        print(f"ERROR: Cannot open image '{image_path}': {e}")
        return 1
    class_name, confidence, all_probs = predict(model, img, transforms, device, class_names)
    print(f"\nImage: {image_path}")
    print_result(class_name, confidence, all_probs, class_names)
    return 0


def run_webcam_mode(model, transforms, device, class_names):
    """Open webcam and run live prediction. Press 'q' or ESC to quit."""
    try:
        import cv2
    except ImportError:
        print("OpenCV (cv2) is not installed. Install with: pip install opencv-python")
        print("Alternatively, use --image flag to predict on a static image.")
        return 1

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("ERROR: Cannot open webcam (camera index 0).")
        print("Use --image flag to test on a static image file instead.")
        return 1

    print("\nWebcam opened. Press 'q' or ESC to quit. Press 's' to save frame.")
    print(DISCLAIMER)
    print()

    frame_count = 0
    PREDICT_EVERY = 15  # predict every N frames to reduce CPU load

    class_name, confidence, all_probs = "---", 0.0, [0.0] * len(class_names)

    while True:
        ret, frame = cap.read()
        if not ret:
            print("ERROR: Failed to capture frame from webcam.")
            break

        frame_count += 1
        if frame_count % PREDICT_EVERY == 0:
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            pil = Image.fromarray(rgb)
            class_name, confidence, all_probs = predict(
                model, pil, transforms, device, class_names
            )
            print(f"  Predicted: {class_name:<12} Confidence: {confidence*100:.1f}%")

        # Overlay on frame
        label = f"AI Result: {class_name}  ({confidence*100:.1f}%)"
        cv2.putText(frame, label, (10, 35),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 200, 0), 2)
        cv2.putText(frame, "NOT a medical diagnosis", (10, 65),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1)

        # Top-3 probs
        ranked = sorted(zip(all_probs, class_names), reverse=True)[:3]
        for i, (p, n) in enumerate(ranked):
            cv2.putText(frame, f"{n}: {p*100:.0f}%", (10, 95 + i * 22),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)

        cv2.imshow("Insect Bite AI Classifier — Research Prototype", frame)

        key = cv2.waitKey(1) & 0xFF
        if key in (ord('q'), 27):  # q or ESC
            print("Exiting.")
            break
        elif key == ord('s'):
            cv2.imwrite("demo_capture.png", frame)
            print("Frame saved to demo_capture.png")

    cap.release()
    cv2.destroyAllWindows()
    return 0


def main():
    parser = argparse.ArgumentParser(description="Insect Bite AI — Live Demo")
    parser.add_argument(
        "--model_path", type=str,
        default="models/insect_bite/final_best_model.pth",
        help="Path to model checkpoint"
    )
    parser.add_argument(
        "--arch", type=str, default="convnext",
        choices=["convnext", "efficientnet"],
        help="Architecture to load"
    )
    parser.add_argument(
        "--image", type=str, default=None,
        help="Path to a single image file (skips webcam)"
    )
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    transforms = get_inference_transforms()
    num_classes = len(CLASS_NAMES)

    print(f"\nInsect Bite AI Classifier — Research Prototype")
    print(f"Architecture : {args.arch}")
    print(f"Checkpoint   : {args.model_path}")
    print(f"Device       : {device}")
    print(f"Classes      : {CLASS_NAMES}")
    print(f"\n{DISCLAIMER}\n")

    try:
        model = load_model(args.model_path, args.arch, num_classes, device)
        print("Model loaded successfully.")
    except FileNotFoundError as e:
        print(f"ERROR: {e}")
        sys.exit(1)
    except Exception as e:
        print(f"ERROR loading model: {e}")
        sys.exit(1)

    if args.image:
        sys.exit(run_image_mode(model, transforms, device, CLASS_NAMES, args.image))
    else:
        sys.exit(run_webcam_mode(model, transforms, device, CLASS_NAMES))


if __name__ == "__main__":
    main()
