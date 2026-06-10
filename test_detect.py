"""
PakshiDrishti v1.3 — Test Detection Script
Run PakshiBirdNet on images to see bounding boxes + labels + behaviour.

Usage:
    # Test on a single image:
    python test_detect.py --image "path/to/bird.jpg"

    # Test on all images in a folder:
    python test_detect.py --folder "data/splits/test/Greater_Spotted_Eagle"

    # Test on a few random test images:
    python test_detect.py --sample 5

Output folder: test_outputs/ (annotated images saved here)
"""

import os
import sys
import random
import shutil
import argparse
import logging
from pathlib import Path

import cv2  # type: ignore
import torch  # type: ignore
import numpy as np  # type: ignore
from PIL import Image  # type: ignore

sys.path.insert(0, str(Path(__file__).resolve().parent))

from backend.config import (
    PAKSHI_WEIGHTS, BEHAVIOUR_CLASSES, PAKSHI_CONF_THRESHOLD,
)
from backend.ai.pakshi_birdnet import PakshiBirdNet, VAL_TRANSFORM

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
logger = logging.getLogger(__name__)

# ── Folder for untrained/unknown bird images ─────────────────────────────────
UNTRAINED_DIR = Path(r"E:\Birds Behaviour\pakshidrishti\data\splits\untrained_birds")
UNTRAINED_DIR.mkdir(parents=True, exist_ok=True)

# BGR colours for behaviour labels (same as detector.py)
BEHAVIOUR_COLOURS_BGR = {
    "perching":         (246, 130, 59),
    "soaring":          (233, 165, 14),
    "ground_foraging":  (11, 158, 245),
    "diving_stooping":  (68, 68, 239),
    "scavenging":       (128, 114, 107),
    "kleptoparasitism": (22, 115, 249),
}
PRIORITY_COLOUR = (0, 165, 255)  # orange for GSE


def load_model(device):
    """Load PakshiBirdNet with trained weights."""
    model = PakshiBirdNet(num_species=7, num_behaviour=6).to(device)

    if PAKSHI_WEIGHTS.exists():
        state = torch.load(str(PAKSHI_WEIGHTS), map_location=device, weights_only=True)
        model.load_state_dict(state)
        logger.info("Loaded PakshiBirdNet from %s", PAKSHI_WEIGHTS)
    else:
        logger.warning("No weights found at %s — using untrained model", PAKSHI_WEIGHTS)

    model.eval()
    return model


def classify_image(model, img_path: Path, device) -> dict:
    """Run PakshiBirdNet on a single image and return prediction."""
    img_pil = Image.open(img_path).convert("RGB")
    tensor = VAL_TRANSFORM(img_pil).unsqueeze(0).to(device)

    with torch.no_grad():
        sp_logits, bh_logits = model(tensor)
    
    sp_probs = torch.softmax(sp_logits, dim=1)[0]
    bh_probs = torch.softmax(bh_logits, dim=1)[0]
    
    sp_conf, sp_idx = torch.max(sp_probs, 0)
    bh_conf, bh_idx = torch.max(bh_probs, 0)
    
    return {
        "species_idx": int(sp_idx.item()),
        "species_conf": float(sp_conf.item()),
        "behaviour": BEHAVIOUR_CLASSES[int(bh_idx.item())],
        "behaviour_conf": float(bh_conf.item())
    }


def annotate_image(img_bgr, pred: dict, img_path: Path):
    """Draw bounding box, species label, and behaviour on the image."""
    H, W = img_bgr.shape[:2]

    # For classification (no YOLO), draw a border around the whole image
    behaviour = pred["behaviour"]
    species_conf = pred["species_conf"]
    behaviour_conf = pred["behaviour_conf"]
    species_idx = pred["species_idx"]

    # Determine labels
    if species_idx == -1 or species_conf < PAKSHI_CONF_THRESHOLD:
        # Untrained bird or low confidence -> DO NOT process
        return img_bgr, False

    SPECIES_NAMES = {
        0: "Greater Spotted Eagle",
        1: "Brahminy Kite",
        2: "Western Marsh Harrier",
        3: "Bar-headed Goose",
        4: "Common Pochard",
        5: "Common Shelduck",
        6: "Cotton Pygmy-Goose"
    }
    species_name = SPECIES_NAMES.get(species_idx, "Unknown Bird")
    is_priority = (species_idx == 0)  # GSE is priority

    # Box colour
    box_colour = PRIORITY_COLOUR if is_priority else BEHAVIOUR_COLOURS_BGR.get(behaviour, (128, 128, 128))
    thickness = 4

    # Draw border box (10% inset)
    pad = int(min(W, H) * 0.05)
    x1, y1, x2, y2 = pad, pad, W - pad, H - pad
    cv2.rectangle(img_bgr, (x1, y1), (x2, y2), box_colour, thickness)

    # Label 1: Species + confidence
    label1 = f"{species_name}  {species_conf:.0%}"
    (tw1, th1), _ = cv2.getTextSize(label1, cv2.FONT_HERSHEY_SIMPLEX, 0.7, 2)

    # Label 2: Behaviour + confidence
    label2 = f"{behaviour.replace('_', ' ')}  {behaviour_conf:.0%}"
    (tw2, th2), _ = cv2.getTextSize(label2, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)

    max_tw = max(tw1, tw2)
    total_h = th1 + th2 + 20

    # Background rectangle
    lx = x1
    ly = max(0, y1 - total_h - 8)
    overlay = img_bgr.copy()
    cv2.rectangle(overlay, (lx, ly), (lx + max_tw + 16, ly + total_h), box_colour, -1)
    cv2.addWeighted(overlay, 0.8, img_bgr, 0.2, 0, img_bgr)

    # Text
    cv2.putText(img_bgr, label1, (lx + 8, ly + th1 + 6),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
    cv2.putText(img_bgr, label2, (lx + 8, ly + th1 + th2 + 14),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 230, 255), 2)

    # Priority badge
    if is_priority:
        badge = "PRIORITY SPECIES"
        (bw, bh), _ = cv2.getTextSize(badge, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        bx = W - bw - 20
        by = 10
        cv2.rectangle(img_bgr, (bx - 4, by), (bx + bw + 4, by + bh + 8), (0, 0, 200), -1)
        cv2.putText(img_bgr, badge, (bx, by + bh + 4),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)

    return img_bgr, True


def main():
    parser = argparse.ArgumentParser(description="PakshiDrishti — Test Bird Detection")
    parser.add_argument("--image", type=str, help="Path to a single image")
    parser.add_argument("--folder", type=str, help="Path to folder of images")
    parser.add_argument("--sample", type=int, default=0, help="Test N random images from test set")
    parser.add_argument("--output", type=str, default="test_outputs", help="Output directory")
    args = parser.parse_args()

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    logger.info("Device: %s", device)

    model = load_model(device)

    # Collect images
    images: list[Path] = []
    if args.image:
        images = [Path(args.image)]
    elif args.folder:
        folder = Path(args.folder)
        images = sorted(folder.glob("*.jpg")) + sorted(folder.glob("*.png"))
    elif args.sample > 0:
        test_dir = Path("data/splits/test/Greater_Spotted_Eagle")
        all_imgs = sorted(test_dir.glob("*.jpg"))
        images = random.sample(all_imgs, min(args.sample, len(all_imgs)))
    else:
        # Default: test 5 random from test set
        test_dir = Path("data/splits/test/Greater_Spotted_Eagle")
        all_imgs = sorted(test_dir.glob("*.jpg"))
        images = random.sample(all_imgs, min(5, len(all_imgs)))

    if not images:
        logger.error("No images found! Use --image, --folder, or --sample")
        sys.exit(1)

    # Output dir
    out_dir = Path(args.output)
    out_dir.mkdir(parents=True, exist_ok=True)

    logger.info("Processing %d images...\n", len(images))

    untrained_count = 0

    for img_path in images:
        pred = classify_image(model, img_path, device)

        # Print results
        species_idx = pred["species_idx"]
        is_known = species_idx != -1 and pred["species_conf"] >= PAKSHI_CONF_THRESHOLD
        SPECIES_NAMES = {
            0: "Greater Spotted Eagle",
            1: "Brahminy Kite",
            2: "Western Marsh Harrier",
            3: "Bar-headed Goose",
            4: "Common Pochard",
            5: "Common Shelduck",
            6: "Cotton Pygmy-Goose"
        }
        species_label = SPECIES_NAMES.get(species_idx, "Unknown/Untrained Bird") if is_known else "Unknown/Untrained Bird"
        
        print(f"{'='*60}")
        print(f"  Image    : {img_path.name}")
        print(f"  Species  : {species_label} ({pred['species_conf']:.1%})")
        print(f"  Behaviour: {pred['behaviour']} ({pred['behaviour_conf']:.1%})")
        print(f"{'='*60}")

        # Annotate and save
        img_bgr = cv2.imread(str(img_path))
        if img_bgr is None:
            logger.warning("Could not read %s", img_path)
            continue

        annotated, detected = annotate_image(img_bgr, pred, img_path)
        
        if detected:
            out_path = out_dir / f"detected_{img_path.name}"
            cv2.imwrite(str(out_path), annotated)
            print(f"  Saved    : {out_path}\n")
        else:
            # ── Copy untrained/unknown bird image to untrained_birds folder ──
            dest_path = UNTRAINED_DIR / img_path.name
            shutil.copy2(str(img_path), str(dest_path))
            untrained_count += 1
            print(f"  Result   : Unknown bird → copied to {UNTRAINED_DIR / img_path.name}")
            print(f"             Not trained on this bird, no box drawn.\n")

    print(f"\n{'='*60}")
    print(f"  SUMMARY")
    print(f"{'='*60}")
    print(f"  Total images tested : {len(images)}")
    print(f"  Detected (trained)  : {len(images) - untrained_count}")
    print(f"  Untrained/Unknown   : {untrained_count}")
    if untrained_count > 0:
        print(f"  Untrained folder    : {UNTRAINED_DIR.resolve()}")
    print(f"  Annotated outputs   : {out_dir.resolve()}")
    print(f"{'='*60}\n")


if __name__ == "__main__":
    main()
