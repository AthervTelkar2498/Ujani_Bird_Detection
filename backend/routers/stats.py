"""
PakshiDrishti v1.3 — Stats Router
MongoDB aggregation pipelines for dashboard analytics.
"""

import logging
from datetime import datetime, timedelta

from fastapi import APIRouter, Query  # type: ignore

from backend.database import get_db

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/api/v1/stats", tags=["stats"])


@router.get("/summary")
async def get_summary():
    """Dashboard summary stats."""
    db = get_db()
    det = db["detections"]

    today_start = datetime.utcnow().replace(hour=0, minute=0, second=0, microsecond=0)

    # Compute total unique birds (images use detections_count, videos use estimated_birds)
    sessions = db["upload_sessions"]
    cursor = sessions.find({"status": "done"})
    total = 0
    today_count = 0
    
    async for s in cursor:
        count = s.get("estimated_birds") if s.get("file_type") == "video" else s.get("detections_count", 0)
        if count is None:
            count = s.get("detections_count", 0)
        total += count
        
        # Check if uploaded today
        upload_time = s.get("uploaded_at")
        if upload_time and upload_time >= today_start:
            today_count += count

    priority = await det.count_documents({"is_priority_species": True, "is_representative": True})

    # Unique species
    species_list = await det.distinct("species_name", {"is_representative": True})
    unique_species = len([s for s in species_list if s != "Unknown_Bird"])

    # Top behaviour
    pipeline = [
        {"$match": {"is_representative": True}},
        {"$group": {"_id": "$behaviour", "count": {"$sum": 1}}},
        {"$sort": {"count": -1}},
        {"$limit": 1},
    ]
    top_bh = await det.aggregate(pipeline).to_list(1)
    top_behaviour = top_bh[0]["_id"] if top_bh else "N/A"

    return {
        "total_detections": total,
        "today_count": today_count,
        "unique_species": unique_species,
        "priority_sightings": priority,
        "top_behaviour": top_behaviour,
    }


@router.get("/by-species")
async def stats_by_species():
    """Detection counts grouped by species."""
    db = get_db()
    pipeline = [
        {"$match": {"is_representative": True}},
        {"$group": {"_id": "$species_name", "count": {"$sum": 1}}},
        {"$sort": {"count": -1}},
    ]
    results = await db["detections"].aggregate(pipeline).to_list(50)
    return [{"species": r["_id"], "count": r["count"]} for r in results]


@router.get("/by-behaviour")
async def stats_by_behaviour():
    """Detection counts grouped by behaviour."""
    db = get_db()
    pipeline = [
        {"$match": {"is_representative": True}},
        {"$group": {"_id": "$behaviour", "count": {"$sum": 1}}},
        {"$sort": {"count": -1}},
    ]
    results = await db["detections"].aggregate(pipeline).to_list(20)
    return [{"behaviour": r["_id"], "count": r["count"]} for r in results]


@router.get("/timeline")
async def stats_timeline(days: int = Query(7, ge=1, le=90)):
    """Detection counts per day for the last N days."""
    db = get_db()
    since = datetime.utcnow() - timedelta(days=days)
    pipeline = [
        {"$match": {"timestamp": {"$gte": since}, "is_representative": True}},
        {"$group": {
            "_id": {
                "$dateToString": {"format": "%Y-%m-%d", "date": "$timestamp"},
            },
            "count": {"$sum": 1},
        }},
        {"$sort": {"_id": 1}},
    ]
    results = await db["detections"].aggregate(pipeline).to_list(days)
    return [{"date": r["_id"], "count": r["count"]} for r in results]


@router.get("/heatmap")
async def stats_heatmap():
    """Hour × day-of-week heatmap data."""
    db = get_db()
    pipeline = [
        {"$match": {"is_representative": True}},
        {"$group": {
            "_id": {
                "hour": {"$hour": "$timestamp"},
                "dow": {"$dayOfWeek": "$timestamp"},
            },
            "count": {"$sum": 1},
        }},
        {"$sort": {"_id.dow": 1, "_id.hour": 1}},
    ]
    results = await db["detections"].aggregate(pipeline).to_list(200)
    return [
        {"hour": r["_id"]["hour"], "day_of_week": r["_id"]["dow"], "count": r["count"]}
        for r in results
    ]
