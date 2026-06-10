"""
PakshiDrishti v1.3 — YOLOv8-S Training Script
Fine-tunes YOLOv8-S on bird dataset using data/splits/dataset.yaml.
GPU: RTX 4050 6GB, batch=16, imgsz=640.
"""

import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from ultralytics import YOLO  # type: ignore
from backend.config import DATASET_YAML, MODELS_DIR

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)


def train():
    """Train YOLOv8-S on bird dataset."""
    if not DATASET_YAML.exists():
        logger.critical("dataset.yaml not found at %s", DATASET_YAML)
        sys.exit(1)

    logger.info("Loading YOLOv8-S pretrained weights...")
    model = YOLO("yolov8s.pt")

    logger.info("Starting training — dataset: %s", DATASET_YAML)
    model.train(
        data=str(DATASET_YAML),
        epochs=100,
        batch=16,
        imgsz=640,
        device=0,
        workers=4,
        project=str(MODELS_DIR),
        name="yolov8s_birds",
        exist_ok=True,
        verbose=True,
    )

    # Copy best weights
    best_src = MODELS_DIR / "yolov8s_birds" / "weights" / "best.pt"
    best_dst = MODELS_DIR / "yolov8s_birds.pt"
    if best_src.exists():
        import shutil
        shutil.copy2(str(best_src), str(best_dst))
        logger.info("Best weights copied → %s", best_dst)
    else:
        logger.warning("best.pt not found at %s", best_src)

    logger.info("YOLO training complete.")


if __name__ == "__main__":
    train()
