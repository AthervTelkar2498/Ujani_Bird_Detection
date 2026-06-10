"""
PakshiDrishti v1.3 — Species Router
CRUD + search for species registry.
"""

import logging

from bson import ObjectId  # type: ignore
from fastapi import APIRouter, HTTPException, Query  # type: ignore

from backend.database import get_db
from backend.models.detection import SpeciesCreate

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/api/v1/species", tags=["species"])


@router.get("")
async def list_species(
    search: str | None = None,
    family: str | None = None,
    priority_only: bool = False,
):
    """List all species in the registry with optional filters."""
    db = get_db()
    query: dict = {}

    if search:
        query["common_name"] = {"$regex": search, "$options": "i"}
    if family:
        query["family"] = family
    if priority_only:
        query["is_priority"] = True

    cursor = db["species_registry"].find(query).sort("common_name", 1)
    items = []
    async for doc in cursor:
        doc["_id"] = str(doc["_id"])

        # Enrich with detection stats
        det_count = await db["detections"].count_documents(
            {"species_name": doc["common_name"], "is_representative": True}
        )
        last_det = await db["detections"].find_one(
            {"species_name": doc["common_name"], "is_representative": True},
            sort=[("timestamp", -1)],
        )
        doc["detection_count"] = det_count
        doc["last_seen"] = last_det["timestamp"].isoformat() if last_det else None

        items.append(doc)

    return items


@router.get("/{code}")
async def get_species(code: str):
    """Get a single species by code."""
    db = get_db()
    doc = await db["species_registry"].find_one({"code": code.upper()})
    if not doc:
        raise HTTPException(status_code=404, detail="Species not found")
    doc["_id"] = str(doc["_id"])
    return doc


@router.post("")
async def create_species(species: SpeciesCreate):
    """Add a new species to the registry."""
    db = get_db()
    existing = await db["species_registry"].find_one({"code": species.code.upper()})
    if existing:
        raise HTTPException(status_code=409, detail="Species code already exists")

    doc = species.model_dump()
    doc["code"] = doc["code"].upper()
    await db["species_registry"].insert_one(doc)
    return {"created": True, "code": doc["code"]}


@router.delete("/{code}")
async def delete_species(code: str):
    """Remove a species from the registry."""
    db = get_db()
    result = await db["species_registry"].delete_one({"code": code.upper()})
    if result.deleted_count == 0:
        raise HTTPException(status_code=404, detail="Species not found")
    return {"deleted": True, "code": code.upper()}
