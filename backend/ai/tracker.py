"""
PakshiDrishti v1.3 — ByteTrack Wrapper
Uses Ultralytics built-in ByteTrack — NO standalone install.
Extracts track_id, velocity, and trajectory from results.
"""

import logging
import math
from typing import Any

logger = logging.getLogger(__name__)


class TrackHistory:
    """Stores per-track trajectory and computes velocity."""

    def __init__(self):
        self._tracks: dict[int, list[list[float]]] = {}

    def update(self, track_id: int, cx: float, cy: float) -> None:
        """Append centre point to track trajectory."""
        if track_id not in self._tracks:
            self._tracks[track_id] = []
        self._tracks[track_id].append([cx, cy])
        # Keep last 30 points max
        if len(self._tracks[track_id]) > 30:
            self._tracks[track_id] = self._tracks[track_id][-30:]

    def get_trajectory(self, track_id: int) -> list[list[float]]:
        """Return trajectory as list of [x, y] points."""
        return self._tracks.get(track_id, [])

    def get_velocity(self, track_id: int) -> float:
        """
        Compute velocity as px/frame from the last 2 trajectory points.
        Returns 0.0 if not enough points.
        """
        points = self._tracks.get(track_id, [])
        if len(points) < 2:
            return 0.0
        p1 = points[-2]
        p2 = points[-1]
        dx = p2[0] - p1[0]
        dy = p2[1] - p1[1]
        return math.sqrt(dx * dx + dy * dy)

    def get_behaviour(self, track_id: int, frame_height: int) -> str:
        """
        Assign a behaviour label based on physics and trajectory.
        - velocity > 40 px/frame downward  → diving_stooping
        - trajectory over 20+ frames       → soaring
        - stationary > 30 frames           → perching
        - two tracks converging fast       → kleptoparasitism
        - bird at y > 70% height, slow     → ground_foraging
        - otherwise                        → scavenging
        """
        points = self._tracks.get(track_id, [])
        if len(points) < 2:
            return "perching"  # default fallback
            
        p2 = points[-1]
        p1 = points[-2]
        velocity = self.get_velocity(track_id)
        dy = p2[1] - p1[1]  # positive is downward in image coords

        # 1. Kleptoparasitism: checking convergence with other tracks
        for other_id, other_points in self._tracks.items():
            if other_id != track_id and len(other_points) >= 2:
                o_p2 = other_points[-1]
                o_p1 = other_points[-2]
                dist_now = math.hypot(p2[0] - o_p2[0], p2[1] - o_p2[1])
                dist_prev = math.hypot(p1[0] - o_p1[0], p1[1] - o_p1[1])
                # If they closed the distance by > 30px in one frame
                if dist_prev - dist_now > 30 and dist_now < 150:
                    return "kleptoparasitism"

        # 2. Diving / Stooping: moving fast downward
        if velocity > 40 and dy > 30:
            return "diving_stooping"

        # 3. Soaring: continuous movement over 20+ frames
        if len(points) >= 20:
            total_dist = math.hypot(p2[0] - points[-20][0], p2[1] - points[-20][1])
            if total_dist > 50:
                return "soaring"

        is_ground_level = p2[1] > (frame_height * 0.70)
        
        # 4. Perching: stationary over 30+ frames
        if len(points) >= 30:
            total_dist_30 = math.hypot(p2[0] - points[-30][0], p2[1] - points[-30][1])
            if total_dist_30 < 20:
                return "perching"

        # 5. Ground Foraging: at bottom of frame, moving slowly
        if is_ground_level and velocity < 10:
            return "ground_foraging"

        # Fallback
        return "scavenging"

    def clear(self) -> None:
        self._tracks.clear()


def extract_tracks(results: Any) -> list[dict]:
    """
    Parse Ultralytics tracking results into a list of track dicts.
    Each dict has: track_id, bbox, confidence, class_id.
    Returns empty list if no detections.
    """
    detections: list[dict] = []

    if results is None or len(results) == 0:
        return detections

    r = results[0]
    if r.boxes is None or len(r.boxes) == 0:
        return detections

    boxes = r.boxes
    for i in range(len(boxes)):
        bbox = boxes.xyxy[i].cpu().tolist()  # [x1, y1, x2, y2]
        conf = float(boxes.conf[i].cpu())
        cls_id = int(boxes.cls[i].cpu())

        track_id: int = -1
        if boxes.id is not None:
            track_id = int(boxes.id[i].cpu())

        detections.append({
            "track_id": track_id,
            "bbox": bbox,
            "confidence": conf,
            "class_id": cls_id,
        })

    return detections
