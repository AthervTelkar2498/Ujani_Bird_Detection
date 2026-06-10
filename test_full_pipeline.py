import cv2
import argparse
from pathlib import Path
import logging
from backend.ai.detector import BirdDetector

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
logger = logging.getLogger(__name__)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--image", required=True, type=str, help="Path to drone image")
    parser.add_argument("--tiled", action="store_true", help="Enable tiled inference")
    parser.add_argument("--conf", type=float, default=None, help="YOLO confidence threshold")
    parser.add_argument("--tile-overlap", type=float, default=None, help="Overlap percentage")
    parser.add_argument("--max-area", type=float, default=None, help="Max box area fraction")
    args = parser.parse_args()

    # Override loaded config dynamically based on CLI args (Ujani Compatibility)
    import backend.config as config
    if args.conf is not None:
        config.YOLO_CONF_THRESHOLD = args.conf
    if args.tile_overlap is not None:
        config.TILE_OVERLAP = args.tile_overlap
    if args.max_area is not None:
        config.SPATIAL_MAX_AREA_FRACTION = args.max_area

    img_path = Path(args.image)
    if not img_path.exists():
        logger.error("Image not found: %s", img_path)
        return

    # Initialize the full PakshiDrishti pipeline
    logger.info("Loading full pipeline (YOLOv8 + ByteTrack + PakshiBirdNet)...")
    detector = BirdDetector()

    # If --tiled is passed, force tiled behaviour by mocking _should_use_tiled
    if args.tiled:
        detector._should_use_tiled = lambda f: True

    # Load image
    frame = cv2.imread(str(img_path))
    if frame is None:
        logger.error("Failed to load image.")
        return

    # Process the frame
    logger.info("Detecting birds...")
    detections = detector.detect_frame(frame, frame_number=0, session_id="test", source_file=img_path.name)

    logger.info("Found %d birds!", len(detections))
    for d in detections:
        logger.info(f" - {d['species_name']} | {d['behaviour']} (YOLO: {d['yolo_confidence']:.2f}, CNN: {d['species_confidence']:.2f})")

    # Get the annotated image out of the detector
    annotated = detector._last_annotated

    if annotated is not None:
        import datetime
        run_id = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        out_dir = Path("test_outputs")
        out_dir.mkdir(exist_ok=True)
        out_path = out_dir / f"full_pipeline_{run_id}_{img_path.name}"
        cv2.imwrite(str(out_path), annotated)
        logger.info("Saved multi-bird annotated image to: %s", out_path)
    else:
        logger.warning("No birds detected, nothing to save.")

if __name__ == "__main__":
    main()
