"""
PakshiDrishti v1.3 — Frame Extractor
Extracts every (fps/2) frames → ~2 fps from video files.
"""

import logging
import os
from pathlib import Path

import cv2  # type: ignore

from backend.config import FRAMES_DIR

logger = logging.getLogger(__name__)


class FrameExtractor:
    """Extract frames from video at ~2 fps using OpenCV."""

    def __init__(self, output_dir: Path | None = None):
        self.output_dir = output_dir or FRAMES_DIR
        self.output_dir.mkdir(parents=True, exist_ok=True)

    def get_video_info(self, video_path: str) -> dict:
        """Return fps, total_frames, width, height, duration."""
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            logger.error("Cannot open video file: %s", video_path)
            raise IOError(f"Cannot open video file: {video_path}")

        info = {
            "fps": cap.get(cv2.CAP_PROP_FPS),
            "total_frames": int(cap.get(cv2.CAP_PROP_FRAME_COUNT)),
            "width": int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
            "height": int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
        }
        info["duration"] = info["total_frames"] / max(info["fps"], 1)
        cap.release()
        return info

    def extract_frames(self, video_path: str, session_id: str) -> list[Path]:
        """
        Extract every (fps/2) frames and save as JPEG.
        Returns list of saved frame paths.
        Skips unreadable frames with a warning.
        """
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            logger.error("Cannot open video file: %s", video_path)
            raise IOError(f"Cannot open video file: {video_path}")

        fps = cap.get(cv2.CAP_PROP_FPS)
        step = max(1, int(fps / 2))  # ~2 fps
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

        session_dir = self.output_dir / session_id
        session_dir.mkdir(parents=True, exist_ok=True)

        saved_paths: list[Path] = []
        frame_idx: int = 0

        while True:
            ret, frame = cap.read()
            if not ret:
                break

            if frame_idx % step == 0:
                if frame is None:
                    logger.warning(
                        "Skipping unreadable frame %d in %s",
                        frame_idx, os.path.basename(video_path),
                    )
                    frame_idx += 1  # type: ignore
                    continue

                fname = session_dir / f"frame_{frame_idx:06d}.jpg"
                cv2.imwrite(str(fname), frame, [cv2.IMWRITE_JPEG_QUALITY, 85])
                saved_paths.append(fname)

            frame_idx += 1  # type: ignore

        cap.release()
        logger.info(
            "Extracted %d frames from %s (total: %d, step: %d)",
            len(saved_paths), os.path.basename(video_path), total, step,
        )
        return saved_paths

    def extract_frames_generator(self, video_path: str):
        """
        Yield (frame_number, frame_bgr) tuples at ~2 fps.
        Skips unreadable frames with a warning.
        """
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            logger.error("Cannot open video file: %s", video_path)
            raise IOError(f"Cannot open video file: {video_path}")

        fps = cap.get(cv2.CAP_PROP_FPS)
        step = max(1, int(fps / 2))
        frame_idx: int = 0

        while True:
            ret, frame = cap.read()
            if not ret:
                break

            if frame_idx % step == 0:
                if frame is None:
                    logger.warning(
                        "Skipping unreadable frame %d in %s",
                        frame_idx, os.path.basename(video_path),
                    )
                else:
                    yield frame_idx, frame

            frame_idx += 1  # type: ignore

        cap.release()
