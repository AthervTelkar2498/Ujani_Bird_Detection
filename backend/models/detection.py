"""
PakshiDrishti v1.3 — Pydantic models for detections and sessions.
"""

from datetime import datetime
from typing import Optional
from pydantic import BaseModel, Field


# ── Detection ──

class DetectionBase(BaseModel):
    """Fields common to all detection documents."""
    session_id: str
    frame_number: int = 0
    bird_id: int = 0
    species_name: str = "Unknown_Bird"
    species_code: str = "UNK"
    family: str = "Unknown"
    behaviour: str = "perching"
    yolo_confidence: float = 0.0
    species_confidence: float = 0.0
    behaviour_confidence: float = 0.0
    combined_confidence: float = 0.0
    bbox: list[float] = Field(default_factory=list)
    velocity: float = 0.0
    trajectory: list[list[float]] = Field(default_factory=list)
    crop_path: str = ""
    image_path: str = ""
    is_priority_species: bool = False
    zone: str = "ujani_dam"
    model_version: str = "hybrid_v1"


class DetectionCreate(DetectionBase):
    """Used when inserting a new detection."""
    timestamp: datetime = Field(default_factory=datetime.utcnow)


class DetectionResponse(DetectionBase):
    """Returned from API with _id as string."""
    id: str = Field(alias="_id")
    timestamp: datetime

    class Config:
        populate_by_name = True


# ── Upload Session ──

class SessionBase(BaseModel):
    session_id: str
    file_name: str
    file_type: str  # "image" or "video"


class SessionCreate(SessionBase):
    uploaded_at: datetime = Field(default_factory=datetime.utcnow)
    total_frames: int = 0
    processed_frames: int = 0
    status: str = "pending"
    detections_count: int = 0
    error_message: str = ""


class SessionResponse(SessionBase):
    id: str = Field(alias="_id")
    uploaded_at: datetime
    total_frames: int
    processed_frames: int
    status: str
    detections_count: int
    error_message: str

    class Config:
        populate_by_name = True


# ── Species Registry ──

class SpeciesBase(BaseModel):
    code: str
    common_name: str
    scientific_name: str
    family: str
    is_priority: bool = False
    conservation_status: str = ""
    habitat: str = ""
    behaviour_notes: str = ""


class SpeciesCreate(SpeciesBase):
    pass


class SpeciesResponse(SpeciesBase):
    id: str = Field(alias="_id")

    class Config:
        populate_by_name = True
