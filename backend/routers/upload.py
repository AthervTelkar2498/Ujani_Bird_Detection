"""
PakshiDrishti v1.3 — Upload Router
Handles file uploads with background processing.
Error handling per FIX 4.
"""

import logging
import os
import uuid
from datetime import datetime
from pathlib import Path

import cv2  # type: ignore
from typing import Any
from fastapi import APIRouter, UploadFile, File, BackgroundTasks, HTTPException, Request, Query  # type: ignore

from backend.config import UPLOAD_DIR, OUTPUT_DIR
from backend.database import get_db
from backend.ai.frame_extractor import FrameExtractor

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/api/v1/upload", tags=["upload"])

ALLOWED_IMAGE_EXTS = {".jpg", ".jpeg", ".png"}
ALLOWED_VIDEO_EXTS = {".mp4", ".avi", ".mov"}
ALLOWED_EXTS = ALLOWED_IMAGE_EXTS | ALLOWED_VIDEO_EXTS
MAX_SIZE_BYTES = 500 * 1024 * 1024  # 500 MB


@router.post("")
async def upload_file(
    request: Request,
    background_tasks: BackgroundTasks,
    file: UploadFile = File(...),
    mode: str = Query("fast", description="Processing mode: 'fast' or 'deep'"),
):
    """Upload image or video for bird detection processing."""
    # Validate file type
    ext = Path(file.filename or "unknown").suffix.lower()
    if ext not in ALLOWED_EXTS:
        raise HTTPException(
            status_code=415,
            detail="Unsupported file type. Use JPG, PNG, MP4, AVI, or MOV.",
        )

    # Read file and check size
    content = await file.read()
    if len(content) > MAX_SIZE_BYTES:
        raise HTTPException(status_code=413, detail="File too large. Max 500 MB.")

    # Create session
    session_id = str(uuid.uuid4())[:12]
    file_type = "image" if ext in ALLOWED_IMAGE_EXTS else "video"

    # Save file to uploads/
    saved_name = f"{session_id}_{file.filename}"
    saved_path = UPLOAD_DIR / saved_name
    with open(saved_path, "wb") as f:
        f.write(content)

    # Determine total frames
    total_frames: int = 1
    if file_type == "video":
        try:
            extractor = FrameExtractor()
            info = extractor.get_video_info(str(saved_path))
            fps = info["fps"]
            step = max(1, int(fps / 2))
            total_frames = info["total_frames"] // step
        except IOError:
            pass

    # Create session document
    db = get_db()
    session_doc = {
        "session_id": session_id,
        "uploaded_at": datetime.utcnow(),
        "file_name": file.filename,
        "file_type": file_type,
        "total_frames": total_frames,
        "processed_frames": 0,
        "status": "pending",
        "detections_count": 0,
        "error_message": "",
    }
    await db["upload_sessions"].insert_one(session_doc)

    # Start background processing
    background_tasks.add_task(
        _process_upload,
        session_id,
        str(saved_path),
        file_type,
        file.filename or "",
        getattr(request.app.state, "detector", None),
        mode,
    )

    logger.info("Upload started: session=%s file=%s type=%s", session_id, file.filename, file_type)
    return {
        "session_id": session_id,
        "file_name": file.filename,
        "file_type": file_type,
        "total_frames": total_frames,
        "status": "pending",
    }


@router.get("/{session_id}/status")
async def get_upload_status(session_id: str):
    """Poll upload processing status."""
    db = get_db()
    session = await db["upload_sessions"].find_one({"session_id": session_id})
    if not session:
        raise HTTPException(status_code=404, detail="Session not found")

    return {
        "session_id": session["session_id"],
        "status": session["status"],
        "processed_frames": session["processed_frames"],
        "total_frames": session["total_frames"],
        "detections_count": session["detections_count"],
        "error_message": session.get("error_message", ""),
        "file_type": session.get("file_type", "image"),
        # Video summary — actual unique bird count
        "estimated_birds": session.get("estimated_birds", None),
        "video_species_summary": session.get("video_species_summary", None),
        "min_frame_count": session.get("min_frame_count", None),
        "max_frame_count": session.get("max_frame_count", None),
    }


async def _auto_register_species(db, detection: dict) -> None:
    """Auto-register a species in the registry if not already present."""
    species_name = detection.get("species_name", "Unknown_Bird")
    species_code = detection.get("species_code", "UNK")
    if species_name == "Unknown_Bird" or species_code == "UNK":
        return

    existing = await db["species_registry"].find_one({"code": species_code})
    if existing:
        return

    species_doc = {
        "code": species_code,
        "common_name": species_name,
        "scientific_name": "",
        "family": detection.get("family", "Unknown"),
        "is_priority": detection.get("is_priority_species", False),
        "conservation_status": "",
        "habitat": "",
        "behaviour_notes": "",
    }
    await db["species_registry"].insert_one(species_doc)
    logger.info("Auto-registered new species: %s (%s)", species_name, species_code)


async def _process_upload(
    session_id: str,
    file_path: str,
    file_type: str,
    source_file: str,
    detector: Any,
    mode: str = "fast",
) -> None:
    """Background task: process uploaded file through detection pipeline."""
    db = get_db()
    sessions = db["upload_sessions"]
    detections_col = db["detections"]

    # Mark as processing
    await sessions.update_one(
        {"session_id": session_id},
        {"$set": {"status": "processing"}},
    )

    total_detections: int = 0
    failed_inserts: int = 0

    try:
        if not detector:
            raise RuntimeError("BirdDetector is not loaded or disabled.")

        force_standard = (mode == "fast")

        if file_type == "image":
            frame = cv2.imread(file_path)
            if frame is None:
                await sessions.update_one(
                    {"session_id": session_id},
                    {"$set": {
                        "status": "error",
                        "error_message": "Image file could not be opened by OpenCV",
                    }},
                )
                return

            dets = detector.process_and_save_frame(
                frame, 0, session_id, source_file, force_standard=force_standard
            )
            image_species_summary = {}
            if dets:
                try:
                    for d in dets:
                        d["is_representative"] = True
                    await detections_col.insert_many(dets)
                    total_detections += len(dets)
                    for d in dets:
                        await _auto_register_species(db, d)
                        sp = d.get("species_name", "Unknown_Bird")
                        image_species_summary[sp] = image_species_summary.get(sp, 0) + 1
                except Exception as e:
                    logger.error("MongoDB insert failed: %s", e)
                    failed_inserts += len(dets)

            await sessions.update_one(
                {"session_id": session_id},
                {"$set": {
                    "processed_frames": 1,
                    "detections_count": total_detections,
                    "estimated_birds": total_detections,
                    "video_species_summary": image_species_summary,
                }},
            )

        else:
            # Video
            extractor = FrameExtractor()
            try:
                info = extractor.get_video_info(file_path)
            except IOError:
                await sessions.update_one(
                    {"session_id": session_id},
                    {"$set": {
                        "status": "error",
                        "error_message": "Video file could not be opened by OpenCV",
                    }},
                )
                return

            processed: int = 0
            # Track per-frame bird counts and species for video summary
            per_frame_counts: list[int] = []
            per_frame_species: list[dict] = []  # list of {species: count} per frame
            frame_numbers: list[int] = []        # list of frame numbers processed

            for frame_num, frame in extractor.extract_frames_generator(file_path):
                dets = detector.process_and_save_frame(
                    frame,
                    frame_num,
                    session_id,
                    source_file,
                    force_standard=force_standard,
                )
                frame_bird_count = len(dets) if dets else 0
                per_frame_counts.append(frame_bird_count)
                frame_numbers.append(frame_num)

                # Track species breakdown for this frame
                frame_species: dict[str, int] = {}
                if dets:
                    for d in dets:
                        sp = d.get("species_name", "Unknown_Bird")
                        frame_species[sp] = frame_species.get(sp, 0) + 1
                    try:
                        await detections_col.insert_many(dets)
                        total_detections += len(dets)
                        for d in dets:
                            await _auto_register_species(db, d)
                    except Exception as e:
                        logger.error("MongoDB insert failed: %s", e)
                        failed_inserts += len(dets)

                per_frame_species.append(frame_species)
                processed += 1
                # Update progress every 10 frames
                if processed % 10 == 0:
                    await sessions.update_one(
                        {"session_id": session_id},
                        {"$set": {
                            "processed_frames": processed,
                            "detections_count": total_detections,
                        }},
                    )

            # ── Compute Video Summary ──
            # Use median per-frame count as the best estimate of actual unique birds
            if per_frame_counts:
                sorted_counts = sorted(per_frame_counts)
                mid = len(sorted_counts) // 2
                if len(sorted_counts) % 2 == 0:
                    estimated_birds = (sorted_counts[mid - 1] + sorted_counts[mid]) // 2
                else:
                    estimated_birds = sorted_counts[mid]

                # Find the frame closest to median count for species breakdown
                best_frame_idx = min(
                    range(len(per_frame_counts)),
                    key=lambda i: abs(per_frame_counts[i] - estimated_birds)
                )
                video_species_summary = per_frame_species[best_frame_idx]

                # Set the detections in this representative frame as representative
                if frame_numbers:
                    rep_frame_num = frame_numbers[best_frame_idx]
                    await detections_col.update_many(
                        {"session_id": session_id, "frame_number": rep_frame_num},
                        {"$set": {"is_representative": True}}
                    )
            else:
                estimated_birds = 0
                video_species_summary = {}

        # Final status
        status = "done"
        error_msg = ""
        if failed_inserts > 0:
            status = "done_with_errors"
            error_msg = f"{failed_inserts} detections failed to save to MongoDB"

        # Build final update
        final_update: dict[str, Any] = {
            "status": status,
            "processed_frames": processed if file_type == "video" else 1,
            "detections_count": total_detections,
            "error_message": error_msg,
        }

        # Add video-specific summary fields
        if file_type == "video":
            final_update["estimated_birds"] = estimated_birds
            final_update["video_species_summary"] = video_species_summary
            final_update["min_frame_count"] = min(per_frame_counts) if per_frame_counts else 0
            final_update["max_frame_count"] = max(per_frame_counts) if per_frame_counts else 0
        else:
            final_update["estimated_birds"] = total_detections
            final_update["video_species_summary"] = image_species_summary

        await sessions.update_one(
            {"session_id": session_id},
            {"$set": final_update},
        )
        logger.info(
            "Upload complete: session=%s detections=%d estimated_birds=%s failed=%d",
            session_id, total_detections,
            estimated_birds if file_type == "video" else total_detections,
            failed_inserts,
        )

    except Exception as e:
        logger.error("Upload processing failed for session %s: %s", session_id, e)
        await sessions.update_one(
            {"session_id": session_id},
            {"$set": {"status": "error", "error_message": str(e)}},
        )


@router.get("/sessions")
async def list_upload_sessions(
    skip: int = Query(0, ge=0),
    limit: int = Query(25, ge=1, le=100),
):
    """List all upload sessions, sorted by upload time."""
    db = get_db()
    cursor = db["upload_sessions"].find({}).sort("uploaded_at", -1).skip(skip).limit(limit)
    items = []
    async for doc in cursor:
        doc["_id"] = str(doc["_id"])
        # Support serializing datetime
        if "uploaded_at" in doc and doc["uploaded_at"]:
            doc["uploaded_at"] = doc["uploaded_at"].isoformat()
        items.append(doc)
    total = await db["upload_sessions"].count_documents({})
    return {"items": items, "total": total}


@router.delete("/sessions/{session_id}")
async def delete_upload_session(session_id: str):
    """Delete an upload session and all its associated detections."""
    db = get_db()
    sess_res = await db["upload_sessions"].delete_one({"session_id": session_id})
    det_res = await db["detections"].delete_many({"session_id": session_id})
    return {
        "deleted": True,
        "session_id": session_id,
        "detections_deleted": det_res.deleted_count,
        "session_deleted": sess_res.deleted_count,
    }
