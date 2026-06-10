"""
Test tiled inference on two Ujani Dam drone images.
Runs the full pipeline: YOLO tiled detect → spatial filter → NMS → PakshiBirdNet classify.
Saves annotated images to test_outputs/.
"""

import sys
import os
import time
import cv2
import numpy as np
from pathlib import Path
from collections import Counter

# Ensure project root is on path
sys.path.insert(0, str(Path(__file__).resolve().parent))

# Force reload .env
os.environ.pop("YOLO_CONF_THRESHOLD", None)
os.environ.pop("SPATIAL_MAX_AREA_FRACTION", None)
os.environ.pop("MIN_BOX_PIXELS", None)
os.environ.pop("TILE_SIZE", None)
os.environ.pop("TILE_OVERLAP", None)

from backend.ai.detector import BirdDetector
from backend.config import (
    YOLO_CONF_THRESHOLD, YOLO_IOU_THRESHOLD,
    TILE_SIZE, TILE_OVERLAP,
    SPATIAL_MAX_AREA_FRACTION, MIN_BOX_PIXELS,
)

OUT_DIR = Path("test_outputs")
OUT_DIR.mkdir(exist_ok=True)

TEST_IMAGES = [
    Path(r"E:\Birds Behaviour\ujani 1 img.jpeg"),
    Path(r"E:\Birds Behaviour\image-2.jpg"),
]


def main():
    print("=" * 70)
    print("PakshiDrishti — Tiled Inference Test")
    print("=" * 70)
    print(f"  YOLO_CONF_THRESHOLD:       {YOLO_CONF_THRESHOLD}")
    print(f"  YOLO_IOU_THRESHOLD:        {YOLO_IOU_THRESHOLD}")
    print(f"  TILE_SIZE:                 {TILE_SIZE}")
    print(f"  TILE_OVERLAP:              {TILE_OVERLAP}")
    print(f"  SPATIAL_MAX_AREA_FRACTION: {SPATIAL_MAX_AREA_FRACTION}")
    print(f"  MIN_BOX_PIXELS:            {MIN_BOX_PIXELS}")
    print()

    # Load detector
    print("Loading BirdDetector (YOLO + PakshiBirdNet)...")
    t0 = time.time()
    detector = BirdDetector()
    print(f"  Loaded in {time.time()-t0:.1f}s\n")

    for img_path in TEST_IMAGES:
        if not img_path.exists():
            print(f"  [SKIP] Not found: {img_path}")
            continue

        print("-" * 70)
        print(f"Image: {img_path.name}")
        frame = cv2.imread(str(img_path))
        h, w = frame.shape[:2]
        print(f"  Resolution: {w}x{h}")
        print(f"  Tiled inference: {detector._should_use_tiled(frame)}")

        t1 = time.time()
        dets = detector.detect_frame(
            frame,
            frame_number=0,
            session_id="test",
            source_file=str(img_path),
        )
        elapsed = time.time() - t1

        print(f"  Detections: {len(dets)}")
        print(f"  Time: {elapsed:.1f}s")

        if dets:
            # Species breakdown
            species_counts = Counter(d["species_name"] for d in dets)
            print(f"\n  Species breakdown:")
            for sp, cnt in species_counts.most_common():
                print(f"    {sp}: {cnt}")

            # Behaviour breakdown
            bh_counts = Counter(d["behaviour"] for d in dets)
            print(f"\n  Behaviour breakdown:")
            for bh, cnt in bh_counts.most_common():
                print(f"    {bh}: {cnt}")

            # Confidence stats
            yolo_confs = [d["yolo_confidence"] for d in dets]
            sp_confs = [d["species_confidence"] for d in dets]
            print(f"\n  YOLO confidence: min={min(yolo_confs):.3f}  max={max(yolo_confs):.3f}  avg={np.mean(yolo_confs):.3f}")
            print(f"  Species confidence: min={min(sp_confs):.3f}  max={max(sp_confs):.3f}  avg={np.mean(sp_confs):.3f}")

        # Save annotated image with count panel
        annotated = detector._last_annotated
        annotated = detector.draw_species_count_panel(annotated, dets)
        out_path = OUT_DIR / f"annotated_{img_path.stem}.jpg"
        cv2.imwrite(str(out_path), annotated, [cv2.IMWRITE_JPEG_QUALITY, 92])
        print(f"\n  Saved: {out_path}")
        print()

    print("=" * 70)
    print("Test complete!")
    print(f"Results in: {OUT_DIR.resolve()}")


if __name__ == "__main__":
    main()
