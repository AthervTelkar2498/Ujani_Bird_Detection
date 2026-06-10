"""
PakshiDrishti v1.3 — Bird Detector
Full pipeline: YOLO detect → ByteTrack → crop → PakshiBirdNet classify.
Supports tiled inference for high-resolution drone images.
Uses BEHAVIOUR_COLOURS_BGR for annotated output.
"""

import logging
import os
import shutil
from datetime import datetime
from pathlib import Path
from typing import Any

import cv2  # type: ignore
import numpy as np  # type: ignore
import torch  # type: ignore
import torchvision  # type: ignore
from PIL import Image  # type: ignore
from ultralytics import YOLO  # type: ignore

from backend.config import (
    YOLO_WEIGHTS, PAKSHI_WEIGHTS, YOLO_CONF_THRESHOLD,
    YOLO_IOU_THRESHOLD, PAKSHI_CONF_THRESHOLD, OUTPUT_DIR, CROPS_DIR,
    BEHAVIOUR_CLASSES, TILE_SIZE, TILE_OVERLAP,
    SPATIAL_MAX_AREA_FRACTION, MIN_BOX_PIXELS,
)
from backend.ai.pakshi_birdnet import PakshiBirdNet, VAL_TRANSFORM
from backend.ai.tracker import TrackHistory, extract_tracks

logger = logging.getLogger(__name__)

# ── BGR colour scheme for OpenCV (see FIX 3) ──
BEHAVIOUR_COLOURS_BGR: dict[str, tuple[int, int, int]] = {
    "perching":         (246, 130, 59),
    "soaring":          (233, 165, 14),
    "ground_foraging":  (11, 158, 245),
    "diving_stooping":  (68, 68, 239),
    "scavenging":       (128, 114, 107),
    "kleptoparasitism": (22, 115, 249),
}

SPECIES_COLOURS_BGR: dict[str, tuple[int, int, int]] = {
    "Bar-headed Goose": (102, 255, 102),
    "Bramhiny Kite": (102, 163, 255),
    "Common Pochard": (255, 102, 224),
    "Common Shelduck": (255, 163, 102),
    "Cotton Pygmy-Goose": (132, 255, 102),
    "Eurasian Wigeon": (102, 102, 255),
    "Ferruginous Duck": (255, 102, 132),
    "Gadwall": (224, 255, 102),
    "Garganey": (102, 255, 255),
    "Graylag Goose": (193, 102, 255),
    "Greater Spotted Eagle": (255, 224, 102),
    "Greater White-fronted Goose": (102, 255, 163),
    "Green-winged Teal": (255, 102, 255),
    "Indian Spot-billed Duck": (102, 224, 255),
    "Knob-billed Duck": (255, 102, 102),
    "Lesser Whistling-Duck": (163, 255, 102),
    "Mallard": (102, 132, 255),
    "Northern Pintail": (255, 132, 102),
    "Western Marsh Harrier": (102, 255, 224),
    "Unknown_Bird": (128, 128, 128),
}

PRIORITY_SPECIES_COLOUR_BGR: tuple[int, int, int] = (0, 165, 255)
WHITE: tuple[int, int, int] = (255, 255, 255)
LABEL_BG_COLOUR: tuple[int, int, int] = (200, 230, 255)

# COCO class 14 = bird (used with pretrained YOLOv8s)
COCO_BIRD_CLASS: int = 14

# Species map — matches dataset.yaml index order (sorted alphabetically)
SPECIES_MAP: dict[int, dict[str, str]] = {
    0:  {"name": "Bar-headed Goose",          "code": "BHG",  "family": "Anatidae"},
    1:  {"name": "Bramhiny Kite",             "code": "BHK",  "family": "Accipitridae"},
    2:  {"name": "Common Pochard",            "code": "CPO",  "family": "Anatidae"},
    3:  {"name": "Common Shelduck",           "code": "CSH",  "family": "Anatidae"},
    4:  {"name": "Cotton Pygmy-Goose",        "code": "CPG",  "family": "Anatidae"},
    5:  {"name": "Eurasian Wigeon",           "code": "EWG",  "family": "Anatidae"},
    6:  {"name": "Ferruginous Duck",          "code": "FDK",  "family": "Anatidae"},
    7:  {"name": "Gadwall",                   "code": "GDW",  "family": "Anatidae"},
    8:  {"name": "Garganey",                  "code": "GGN",  "family": "Anatidae"},
    9:  {"name": "Graylag Goose",             "code": "GLG",  "family": "Anatidae"},
    10: {"name": "Greater Spotted Eagle",     "code": "GSE",  "family": "Accipitridae"},
    11: {"name": "Greater White-fronted Goose","code": "GWG", "family": "Anatidae"},
    12: {"name": "Green-winged Teal",         "code": "GWT",  "family": "Anatidae"},
    13: {"name": "Indian Spot-billed Duck",   "code": "ISBD", "family": "Anatidae"},
    14: {"name": "Knob-billed Duck",          "code": "KBD",  "family": "Anatidae"},
    15: {"name": "Lesser Whistling-Duck",     "code": "LWD",  "family": "Anatidae"},
    16: {"name": "Mallard",                   "code": "MAL",  "family": "Anatidae"},
    17: {"name": "Northern Pintail",          "code": "NPT",  "family": "Anatidae"},
    18: {"name": "Western Marsh Harrier",     "code": "WMH",  "family": "Accipitridae"},
}
SPECIES_CLASSES = [v["name"] for v in SPECIES_MAP.values()]
SPECIES_CODES = [v["code"] for v in SPECIES_MAP.values()]
PRIORITY_SPECIES_CODES = ["GSE", "WMH", "FDK"]  # endangered/vulnerable species

# ── Folder for untrained/unknown bird images ─────────────────────────────────
UNTRAINED_DIR = Path(r"E:\Birds Behaviour\pakshidrishti\data\splits\untrained_birds")
UNTRAINED_DIR.mkdir(parents=True, exist_ok=True)


def spatial_max_area_filter(
    boxes: list[list[int]],
    scores: list[float],
    frame_h: int,
    frame_w: int,
    max_fraction: float = 0.01,    # Reject massive false-positive boxes (e.g. > 1% of image)
    min_pixels: int = 10,          # 3×3 = 10 px minimum
) -> tuple[list, list]:
    """
    Remove bounding boxes that are biologically impossible.
    A bird from drone altitude cannot be larger than 0.5% of
    the image. This filter allows conf=0.10 without false
    positives on water reflections, islands, or glare.
    """
    img_area = frame_h * frame_w
    max_area = img_area * max_fraction

    keep_b, keep_s = [], []
    for box, score in zip(boxes, scores):
        x1, y1, x2, y2 = box
        area = (x2 - x1) * (y2 - y1)
        if min_pixels <= area <= max_area:
            keep_b.append(box)
            keep_s.append(score)

    return keep_b, keep_s


class BirdDetector:
    """
    End-to-end bird detection and classification.
    Loads YOLOv8-S and PakshiBirdNet at startup.
    Supports tiled inference for high-resolution drone images.
    """

    def __init__(
        self,
        yolo_weights: Path | str | None = None,
        pakshi_weights: Path | str | None = None,
        device: str = "cuda:0",
        num_species: int = 19,
        num_behaviour: int = 6,
    ):
        self.device = torch.device(device if torch.cuda.is_available() else "cpu")

        # ── Load YOLO ──
        yolo_path = Path(yolo_weights) if yolo_weights else YOLO_WEIGHTS
        if not yolo_path.exists():
            logger.critical("YOLO weights not found at %s. Run train_yolo.py first.", yolo_path)
            raise FileNotFoundError(
                f"YOLO weights not found at {yolo_path}. Run train_yolo.py first."
            )
        self.yolo = YOLO(str(yolo_path))
        self.yolo.to(self.device)
        logger.info("YOLOv8 loaded from %s on %s", yolo_path, self.device)

        # ── Load PakshiBirdNet ──
        self.pakshi = PakshiBirdNet(
            num_species=num_species,
            num_behaviour=num_behaviour,
        ).to(self.device)

        pakshi_path = Path(pakshi_weights) if pakshi_weights else PAKSHI_WEIGHTS
        if pakshi_path.exists():
            state = torch.load(str(pakshi_path), map_location=self.device, weights_only=True)
            self.pakshi.load_state_dict(state)
            logger.info("PakshiBirdNet loaded from %s (%d params)",
                        pakshi_path, self.pakshi.count_parameters())
        else:
            logger.warning("PakshiBirdNet weights not found at %s. Using untrained model.", pakshi_path)

        self.pakshi.eval()
        self.track_history = TrackHistory()
        self.val_transform = VAL_TRANSFORM

    # ── Tiled inference decision ──
    def _should_use_tiled(self, frame: np.ndarray) -> bool:
        """
        Use tiled inference when the image is larger than
        1280×720 (standard drone photos are 4000-5000px wide).
        For small images use normal single-pass YOLO.
        """
        h, w = frame.shape[:2]
        return w > 1280 or h > 720

    @staticmethod
    def _deduplicate_by_centre(
        boxes: list[list[int]],
        scores: list[float],
        min_distance: int = 15,
    ) -> tuple[list, list]:
        """
        After NMS, remove boxes whose centres are within
        min_distance pixels of a higher-confidence box.
        Catches tile-border duplicates that IoU-based NMS misses.
        """
        if not boxes:
            return boxes, scores
        order = sorted(range(len(boxes)), key=lambda i: scores[i], reverse=True)
        centres = [((b[0]+b[2])//2, (b[1]+b[3])//2) for b in boxes]
        kept, suppressed = [], set()
        for i in order:
            if i in suppressed:
                continue
            kept.append(i)
            cx_i, cy_i = centres[i]
            for j in order:
                if j in suppressed or j == i:
                    continue
                cx_j, cy_j = centres[j]
                if ((cx_i - cx_j)**2 + (cy_i - cy_j)**2)**0.5 < min_distance:
                    suppressed.add(j)
        return [boxes[i] for i in kept], [scores[i] for i in kept]

    @staticmethod
    def _filter_vertical_shadows(
        boxes: list[list[int]],
        scores: list[float],
        max_gap: int = 12,
        max_center_ratio: float = 1.4,
    ) -> tuple[list, list]:
        """
        Remove shadow/reflection double-detections.
        Shadows/reflections appear directly below the bird, have lower confidence,
        and are vertically aligned with the bird.
        """
        if not boxes:
            return boxes, scores

        order = sorted(range(len(boxes)), key=lambda i: scores[i], reverse=True)
        suppressed = set()

        for i in order:
            if i in suppressed:
                continue
            x1_A, y1_A, x2_A, y2_A = boxes[i]
            w_A = x2_A - x1_A
            h_A = y2_A - y1_A
            cx_A = (x1_A + x2_A) / 2
            cy_A = (y1_A + y2_A) / 2

            for j in order:
                if j in suppressed or j == i:
                    continue
                x1_B, y1_B, x2_B, y2_B = boxes[j]
                w_B = x2_B - x1_B
                h_B = y2_B - y1_B
                cx_B = (x1_B + x2_B) / 2
                cy_B = (y1_B + y2_B) / 2

                # Check if B is vertically below A
                if cy_B > cy_A:
                    # Horizontal overlap fraction
                    x_overlap = max(0, min(x2_A, x2_B) - max(x1_A, x1_B))
                    x_overlap_frac = x_overlap / min(w_A, w_B)

                    # Vertical gap between bottom of A and top of B
                    y_gap = y1_B - y2_A

                    # If they are horizontally aligned (overlap > 50%) and vertically close/overlapping
                    if x_overlap_frac > 0.50 and y_gap < max_gap and (cy_B - cy_A) < max_center_ratio * max(h_A, h_B):
                        suppressed.add(j)

        keep = [idx for idx in range(len(boxes)) if idx not in suppressed]
        return [boxes[idx] for idx in keep], [scores[idx] for idx in keep]

    # ── Tiled inference for high-res drone images ──
    def detect_tiled(
        self,
        frame: np.ndarray,
        tile_size: int = 640,
        overlap: float = 0.20,
        conf: float = 0.10,
        iou_nms: float = 0.30,
    ) -> list[dict]:
        """
        Slice frame into overlapping tiles, run YOLO on each tile,
        remap coordinates to the original frame, apply Global NMS.

        Per-tile YOLO uses high IoU (0.70) to preserve dense flocks.
        Global NMS uses low IoU (0.30) to aggressively merge tile-border duplicates.
        """
        frame_h, frame_w = frame.shape[:2]
        step = int(tile_size * (1.0 - overlap))

        all_boxes = []    # [x1, y1, x2, y2] in global coords
        all_scores = []   # yolo confidence per box

        # Generate tile grid
        y_starts = list(range(0, frame_h, step))
        if y_starts[-1] + tile_size > frame_h:
            y_starts[-1] = max(0, frame_h - tile_size)

        x_starts = list(range(0, frame_w, step))
        if x_starts[-1] + tile_size > frame_w:
            x_starts[-1] = max(0, frame_w - tile_size)

        # De-duplicate start positions
        y_starts = sorted(set(y_starts))
        x_starts = sorted(set(x_starts))

        n_tiles = len(y_starts) * len(x_starts)
        logger.info("Tiled inference: %dx%d frame → %d tiles (%dpx, %.0f%% overlap)",
                     frame_w, frame_h, n_tiles, tile_size, overlap * 100)

        for y0 in y_starts:
            for x0 in x_starts:
                x1_tile = x0
                y1_tile = y0
                x2_tile = min(x0 + tile_size, frame_w)
                y2_tile = min(y0 + tile_size, frame_h)

                # Ensure tile size is always tile_size x tile_size (unless image is smaller)
                if x2_tile - x1_tile < tile_size and x1_tile > 0: x1_tile = max(0, x2_tile - tile_size)
                if y2_tile - y1_tile < tile_size and y1_tile > 0: y1_tile = max(0, y2_tile - tile_size)

                tile = frame[y1_tile:y2_tile, x1_tile:x2_tile]

                # Run YOLO on this tile — HIGH IoU (0.70) to preserve dense birds within tile
                results = self.yolo(
                    tile,
                    conf=conf,
                    iou=0.70,
                    verbose=False,
                )

                if not results or results[0].boxes is None:
                    continue

                for box in results[0].boxes:
                    # Box coords are relative to this tile
                    bx1, by1, bx2, by2 = map(int, box.xyxy[0].cpu())

                    # Remap to global frame coords
                    gx1 = max(0, min(x1_tile + bx1, frame_w - 1))
                    gy1 = max(0, min(y1_tile + by1, frame_h - 1))
                    gx2 = max(0, min(x1_tile + bx2, frame_w - 1))
                    gy2 = max(0, min(y1_tile + by2, frame_h - 1))

                    conf_val = float(box.conf[0].cpu())
                    all_boxes.append([gx1, gy1, gx2, gy2])
                    all_scores.append(conf_val)

        if not all_boxes:
            return []

        # ── Smart bird filter: reject non-bird detections ──
        MAX_BOX_AREA = frame_h * frame_w * 0.003  # Bird can't be > 0.3% of image
        MAX_SIDE = 80   # Single side can't exceed 80px from drone altitude
        MAX_ASPECT = 3.0  # Birds are roughly square from above

        filtered_boxes, filtered_scores = [], []
        for box, score in zip(all_boxes, all_scores):
            x1, y1, x2, y2 = box
            bw, bh = x2 - x1, y2 - y1
            area = bw * bh
            if area < MIN_BOX_PIXELS or area > MAX_BOX_AREA:
                continue
            if max(bw, bh) > MAX_SIDE:
                continue
            aspect = max(bw, bh) / max(min(bw, bh), 1)
            if aspect > MAX_ASPECT:
                continue
            filtered_boxes.append(box)
            filtered_scores.append(score)

        if not filtered_boxes:
            return []

        # ── Stage 1: IoU NMS — remove boxes overlapping > iou_nms (same bird) ──
        # Tile overlap (40%) causes the same bird to be detected in 2-4 tiles
        # with slightly different box coordinates. iou_nms merges these.
        boxes_tensor = torch.tensor(filtered_boxes, dtype=torch.float32)
        scores_tensor = torch.tensor(filtered_scores, dtype=torch.float32)
        keep_indices = torchvision.ops.nms(boxes_tensor, scores_tensor, iou_nms)
        nms_boxes  = [filtered_boxes[i] for i in keep_indices.tolist()]
        nms_scores = [filtered_scores[i] for i in keep_indices.tolist()]

        # ── Stage 2: Centre-distance dedup (15px) — catch remaining tile dupes ──
        # Some tile duplicates have < 50% IoU overlap but nearly identical centres.
        # 15px catches these without merging real adjacent birds (which are 20-40px apart).
        dedup_boxes, dedup_scores = self._deduplicate_by_centre(
            nms_boxes, nms_scores, min_distance=15
        )

        # ── Stage 3: Vertical shadow/reflection filter ──
        # Shadows/reflections appear directly below the bird. We suppress the bottom box
        # if it is vertically aligned and vertically close to a higher-scoring top box.
        final_boxes, final_scores = self._filter_vertical_shadows(
            dedup_boxes, dedup_scores, max_gap=12
        )

        final = []
        for box, score in zip(final_boxes, final_scores):
            final.append({
                "x1": box[0], "y1": box[1],
                "x2": box[2], "y2": box[3],
                "yolo_conf": score,
                "track_id":  -1,
            })

        logger.info("Tiled inference: %d raw → %d filtered → %d NMS → %d dedup → %d final (shadows removed)",
                     len(all_boxes), len(filtered_boxes), len(nms_boxes), len(dedup_boxes), len(final))
        return final

    def classify_batch(self, crops: list[np.ndarray]) -> list[dict]:
        """
        Run PakshiBirdNet on ALL bird crops from one frame
        in a single batched GPU forward pass.
        """
        if not crops:
            return []

        # Build batch tensor — all crops preprocessed together
        tensors = []
        for crop_bgr in crops:
            # BGR → RGB → PIL → val_transform → tensor
            rgb = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB)
            pil_img = Image.fromarray(rgb)
            tensor = self.val_transform(pil_img)   # shape: [3, 224, 224]
            tensors.append(tensor)

        # Stack into batch: [N, 3, 224, 224]
        batch = torch.stack(tensors).to(self.device)

        # Single forward pass for ALL N birds
        with torch.no_grad():
            sp_logits, bh_logits = self.pakshi(batch)

        # Decode each result
        sp_probs = torch.softmax(sp_logits, dim=1).cpu().numpy()
        bh_probs = torch.softmax(bh_logits, dim=1).cpu().numpy()

        results = []
        for i in range(len(crops)):
            sp_idx    = int(np.argmax(sp_probs[i]))
            sp_conf   = float(sp_probs[i][sp_idx])
            bh_idx    = int(np.argmax(bh_probs[i]))
            bh_conf   = float(bh_probs[i][bh_idx])

            # Apply species confidence threshold
            if sp_conf < PAKSHI_CONF_THRESHOLD:
                sp_name = "Unknown_Bird"
                sp_code = "UNK"
                family = "Unknown"
            else:
                sp_name = SPECIES_CLASSES[sp_idx] if sp_idx < len(SPECIES_CLASSES) else "Unknown_Bird"
                sp_code = SPECIES_CODES[sp_idx] if sp_idx < len(SPECIES_CODES) else "UNK"
                family = SPECIES_MAP.get(sp_idx, {}).get("family", "Unknown")

            results.append({
                "species_name":        sp_name,
                "species_code":        sp_code,
                "species_confidence":  sp_conf,
                "family":              family,
                "behaviour":           BEHAVIOUR_CLASSES[bh_idx],
                "behaviour_idx":       bh_idx,
                "behaviour_confidence": bh_conf,
            })

        return results

    def _get_padded_crop(self, frame: np.ndarray, x1: int, y1: int, x2: int, y2: int) -> np.ndarray:
        """Extract a crop from the frame with 10% padding, clamped to frame bounds."""
        H, W = frame.shape[:2]
        pad_x = int((x2 - x1) * 0.10)
        pad_y = int((y2 - y1) * 0.10)
        x1p = max(0, x1 - pad_x)
        y1p = max(0, y1 - pad_y)
        x2p = min(W - 1, x2 + pad_x)
        y2p = min(H - 1, y2 + pad_y)
        return frame[y1p:y2p, x1p:x2p]

    def detect_frame(
        self,
        frame: np.ndarray,
        frame_number: int = 0,
        session_id: str = "",
        source_file: str = "",
        force_standard: bool = False,
    ) -> list[dict[str, Any]]:
        """
        Run full pipeline on a single BGR frame.
        Auto-selects tiled inference for high-res images.
        """
        H, W = frame.shape[:2]

        all_boxes = []    # (x1, y1, x2, y2, yolo_conf, track_id)
        all_crops = []

        if self._should_use_tiled(frame) and not force_standard:
            # ── High-res drone image → tiled inference ──
            tiled_dets = self.detect_tiled(
                frame,
                tile_size=TILE_SIZE,
                overlap=TILE_OVERLAP,
                conf=YOLO_CONF_THRESHOLD,
                iou_nms=0.35,
            )
            for det in tiled_dets:
                x1, y1, x2, y2 = det["x1"], det["y1"], det["x2"], det["y2"]
                crop = self._get_padded_crop(frame, x1, y1, x2, y2)
                if crop.shape[0] < 5 or crop.shape[1] < 5:
                    continue
                all_boxes.append((x1, y1, x2, y2, det["yolo_conf"], det["track_id"]))
                all_crops.append(crop)
        else:
            # ── Standard webcam / small image → YOLO + ByteTrack ──
            results = self.yolo.track(
                frame,
                tracker="bytetrack.yaml",
                persist=True,
                conf=YOLO_CONF_THRESHOLD,
                iou=YOLO_IOU_THRESHOLD,
                verbose=False,
            )

            if results and results[0].boxes:
                raw_boxes = []
                raw_crops = []
                for box in results[0].boxes:
                    x1, y1, x2, y2 = map(int, box.xyxy[0])
                    track_id = int(box.id[0]) if box.id is not None else -1
                    yolo_conf = float(box.conf[0])

                    crop = self._get_padded_crop(frame, x1, y1, x2, y2)
                    if crop.shape[0] < 5 or crop.shape[1] < 5:
                        continue

                    raw_boxes.append((x1, y1, x2, y2, yolo_conf, track_id))
                    raw_crops.append(crop)

                if raw_boxes:
                    # Apply class-agnostic NMS to remove duplicates across different predicted classes
                    boxes_t = torch.tensor([b[:4] for b in raw_boxes], dtype=torch.float32)
                    scores_t = torch.tensor([b[4] for b in raw_boxes], dtype=torch.float32)
                    keep = torchvision.ops.nms(boxes_t, scores_t, 0.35)
                    for idx in keep.tolist():
                        all_boxes.append(raw_boxes[idx])
                        all_crops.append(raw_crops[idx])

        # ── Classify ALL crops in ONE GPU batch call ──
        classifications = self.classify_batch(all_crops)

        # ── Draw ALL boxes and build docs ──
        annotated = frame.copy()
        detection_docs = []

        for i, (bbox_info, cls) in enumerate(zip(all_boxes, classifications)):
            x1, y1, x2, y2, yolo_conf, track_id = bbox_info

            # Save individual crop
            crop_fname = f"{session_id}_f{frame_number:06d}_t{track_id}.jpg"
            crop_path = CROPS_DIR / crop_fname
            cv2.imwrite(str(crop_path), all_crops[i], [cv2.IMWRITE_JPEG_QUALITY, 85])

            # Save unknown to untrained folder if necessary
            if cls["species_code"] == "UNK":
                untrained_fname = f"untrained_f{frame_number:06d}_t{track_id}.jpg"
                untrained_path = UNTRAINED_DIR / untrained_fname
                cv2.imwrite(str(untrained_path), all_crops[i], [cv2.IMWRITE_JPEG_QUALITY, 92])

            is_priority = (cls["species_code"] in PRIORITY_SPECIES_CODES)

            # Update track history for velocity and behaviour (do this before drawing)
            cx, cy = (x1 + x2) / 2.0, (y1 + y2) / 2.0
            self.track_history.update(track_id, cx, cy)
            velocity = self.track_history.get_velocity(track_id)
            trajectory = self.track_history.get_trajectory(track_id)

            # ── PHYSICS-BASED BEHAVIOUR OVERRIDE ──
            # The CNN behaviour head is trained on static crops. But for video,
            # physical trajectory is much more reliable than static visual estimation.
            if track_id != -1:
                physics_bh = self.track_history.get_behaviour(track_id, frame.shape[0])
                cls["behaviour"] = physics_bh
                cls["behaviour_confidence"] = 0.95  # Physics is high confidence

            # Draw bbox on annotated frame
            annotated = self.draw_detection_box(
                annotated, x1, y1, x2, y2,
                cls["species_name"], cls["species_confidence"],
                cls["behaviour"],    cls["behaviour_confidence"],
                is_priority=is_priority,
            )

            # Combined confidence
            combined_conf = 0.6 * yolo_conf + 0.4 * cls["species_confidence"]

            # Build MongoDB document
            det_doc = {
                "timestamp": datetime.utcnow(),
                "session_id": session_id,
                "frame_number": frame_number,
                "bird_id": track_id,
                "species_name": cls["species_name"],
                "species_code": cls["species_code"],
                "family": cls["family"],
                "behaviour": cls["behaviour"],
                "yolo_confidence": round(yolo_conf, 4),
                "species_confidence": round(cls["species_confidence"], 4),
                "behaviour_confidence": round(cls["behaviour_confidence"], 4),
                "combined_confidence": round(combined_conf, 4),
                "bbox": [x1, y1, x2, y2],
                "velocity": round(velocity, 2),
                "trajectory": trajectory[-10:],
                "crop_path": crop_fname,
                "image_path": "", # set in process_and_save_frame
                "is_priority_species": is_priority,
                "zone": "ujani_dam",
                "model_version": "resnet18_v2",
                "source_file": source_file,
            }
            detection_docs.append(det_doc)

        # Store annotated frame in frame object for later saving
        self._last_annotated = annotated
        return detection_docs

    def draw_detection_box(
        self,
        frame: np.ndarray,
        x1: int, y1: int, x2: int, y2: int,
        species_name: str, species_conf: float,
        behaviour: str, behaviour_conf: float,
        is_priority: bool = False,
    ) -> np.ndarray:
        """
        Draw ONE clean bounding box on the frame.
        NO text labels — labels are shown as tooltips in the
        React frontend, not burned into the image.

        Box colour is uniquely determined by the bird species.
        Small dot drawn at box centre to mark bird position.
        """
        colour = SPECIES_COLOURS_BGR.get(species_name, (128, 128, 128))
        thickness = 2

        # Draw clean bounding box — NO text
        cv2.rectangle(frame, (x1, y1), (x2, y2), colour, thickness)

        # Draw small filled circle at box centre
        cx = (x1 + x2) // 2
        cy = (y1 + y2) // 2
        cv2.circle(frame, (cx, cy), 3, colour, -1)

        return frame

    def draw_species_count_panel(
        self,
        frame: np.ndarray,
        detections: list[dict],
    ) -> np.ndarray:
        """
        Draws a summary panel in the top-left corner of the frame
        showing count of each species detected in this frame.
        """
        from collections import Counter

        species_counts = Counter(d["species_name"] for d in detections)
        total = sum(species_counts.values())

        lines = ["PakshiDrishti Detections"]
        for species, count in sorted(
            species_counts.items(), key=lambda x: (-x[1], x[0])
        ):
            prefix = "* " if any(
                d.get("is_priority_species") and d["species_name"] == species
                for d in detections
            ) else "  "
            lines.append(f"{prefix}{species}: {count}")
        lines.append(f"Total birds: {total}")

        font = cv2.FONT_HERSHEY_SIMPLEX
        font_scale = 0.52
        font_thick = 1
        pad = 8
        line_h = 22

        max_w = max(
            cv2.getTextSize(l, font, font_scale, font_thick)[0][0] for l in lines
        )
        panel_w = max_w + pad * 2
        panel_h = len(lines) * line_h + pad * 2

        # Dark semi-transparent background
        overlay = frame.copy()
        cv2.rectangle(overlay, (5, 5), (5 + panel_w, 5 + panel_h),
                       (26, 77, 46), -1)
        cv2.addWeighted(overlay, 0.82, frame, 0.18, 0, frame)

        # Green border
        cv2.rectangle(frame, (5, 5), (5 + panel_w, 5 + panel_h),
                       (74, 222, 128), 1)

        # Text lines
        for i, line in enumerate(lines):
            y = 5 + pad + (i + 1) * line_h - 4
            if i == 0:
                color = (74, 222, 128)       # title: bright green
            elif line.startswith("*"):
                color = (0, 165, 255)        # priority: amber/orange
            elif line.startswith("Total"):
                color = (255, 255, 255)      # total: white
            else:
                color = (220, 255, 220)      # normal: light green
            cv2.putText(frame, line, (5 + pad, y),
                        font, font_scale, color, font_thick, cv2.LINE_AA)

        return frame

    def process_and_save_frame(
        self,
        frame: np.ndarray,
        frame_number: int,
        session_id: str,
        source_file: str,
        force_standard: bool = False,
    ) -> list[dict[str, Any]]:
        """
        Detect, annotate, and save the frame.
        Returns detection dicts with image_path set.
        """
        dets = self.detect_frame(frame, frame_number, session_id, source_file, force_standard=force_standard)

        # Save ONE annotated frame for ALL detections in this frame
        if dets:
            ann_fname = f"{session_id}_annotated_{frame_number:06d}.jpg"
            ann_path = OUTPUT_DIR / ann_fname
            cv2.imwrite(str(ann_path), self._last_annotated, [cv2.IMWRITE_JPEG_QUALITY, 85])

            for d in dets:
                d["image_path"] = ann_fname

        return dets

