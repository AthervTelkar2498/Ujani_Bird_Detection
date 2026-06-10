"""
PakshiDrishti v1.3.1 — Configuration (updated 2026-04-29)
Loads all settings from .env using python-dotenv.
"""

import os
import logging
from pathlib import Path
from dotenv import load_dotenv

logger = logging.getLogger(__name__)

# Resolve paths relative to project root (one level above backend/)
BACKEND_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = BACKEND_DIR.parent

# Load .env from project root
dotenv_path = PROJECT_ROOT / ".env"
load_dotenv(dotenv_path=str(dotenv_path))

# ── MongoDB ──
MONGO_URI: str = os.getenv("MONGO_URI", "mongodb://localhost:27017")
DB_NAME: str = os.getenv("DB_NAME", "pakshidrishti")

# ── Model weights ──
YOLO_WEIGHTS: Path = PROJECT_ROOT / os.getenv("YOLO_WEIGHTS", "models_weights/yolov8s_birds.pt")
PAKSHI_WEIGHTS: Path = PROJECT_ROOT / os.getenv("PAKSHI_WEIGHTS", "models_weights/pakshi_birdnet.pt")

# ── Confidence thresholds ──
YOLO_CONF_THRESHOLD: float = float(os.getenv("YOLO_CONF_THRESHOLD", "0.10"))
PAKSHI_CONF_THRESHOLD: float = float(os.getenv("PAKSHI_CONF_THRESHOLD", "0.18"))
YOLO_IOU_THRESHOLD: float = float(os.getenv("YOLO_IOU_THRESHOLD", "0.45"))

# ── Tiled inference (for high-res drone images) ──
TILE_SIZE: int = int(os.getenv("TILE_SIZE", "640"))
TILE_OVERLAP: float = float(os.getenv("TILE_OVERLAP", "0.20"))

# ── Spatial filter (reject biologically impossible detections) ──
SPATIAL_MAX_AREA_FRACTION: float = float(os.getenv("SPATIAL_MAX_AREA_FRACTION", "0.005"))  # 0.5% of image area
MIN_BOX_PIXELS: int = int(os.getenv("MIN_BOX_PIXELS", "400"))  # reject boxes < 20×20 px

# ── Directories ──
UPLOAD_DIR: Path = BACKEND_DIR / os.getenv("UPLOAD_DIR", "uploads")
OUTPUT_DIR: Path = BACKEND_DIR / os.getenv("OUTPUT_DIR", "outputs")
CROPS_DIR: Path = OUTPUT_DIR / "crops"
FRAMES_DIR: Path = PROJECT_ROOT / "data" / "frames"
SPLITS_DIR: Path = PROJECT_ROOT / "data" / "splits"
DATASET_YAML: Path = SPLITS_DIR / "dataset.yaml"
MODELS_DIR: Path = PROJECT_ROOT / "models_weights"

# ── Server ──
BACKEND_PORT: int = int(os.getenv("BACKEND_PORT", "8000"))
CORS_ORIGIN: str = os.getenv("CORS_ORIGIN", "http://localhost:5173")

# ── Ensure directories exist ──
for d in [UPLOAD_DIR, OUTPUT_DIR, CROPS_DIR, FRAMES_DIR, MODELS_DIR]:
    d.mkdir(parents=True, exist_ok=True)

# ── Dataset config ──
BEHAVIOUR_CLASSES: list[str] = [
    "perching", "soaring", "ground_foraging",
    "diving_stooping", "scavenging", "kleptoparasitism",
]
NUM_BEHAVIOURS: int = len(BEHAVIOUR_CLASSES)
BEHAVIOUR_TO_IDX: dict[str, int] = {b: i for i, b in enumerate(BEHAVIOUR_CLASSES)}

logger.info("Config loaded — project root: %s", PROJECT_ROOT)
