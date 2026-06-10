"""
PakshiDrishti v1.4 — Detections Router
CRUD + filtering + pagination + grouped view + Excel export.
"""

import io
import logging
from collections import Counter, defaultdict
from datetime import datetime, timedelta
from typing import Optional

from bson import ObjectId  # type: ignore
from fastapi import APIRouter, HTTPException, Query  # type: ignore
from fastapi.responses import StreamingResponse  # type: ignore

from backend.database import get_db

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/api/v1/detections", tags=["detections"])


@router.get("")
async def list_detections(
    skip: int = Query(0, ge=0),
    limit: int = Query(25, ge=1, le=100),
    species_name: str | None = None,
    behaviour: str | None = None,
    date_from: str | None = None,
    date_to: str | None = None,
    priority_only: bool = False,
):
    """List detections with filtering and pagination."""
    db = get_db()
    query: dict = {}

    if species_name:
        query["species_name"] = species_name
    if behaviour:
        query["behaviour"] = behaviour
    if priority_only:
        query["is_priority_species"] = True
    if date_from:
        query.setdefault("timestamp", {})["$gte"] = datetime.fromisoformat(date_from)
    if date_to:
        query.setdefault("timestamp", {})["$lte"] = datetime.fromisoformat(date_to)

    cursor = db["detections"].find(query).sort("timestamp", -1).skip(skip).limit(limit)
    items = []
    async for doc in cursor:
        doc["_id"] = str(doc["_id"])
        items.append(doc)

    total = await db["detections"].count_documents(query)
    return {"items": items, "total": total}


@router.get("/recent")
async def recent_detections(hours: int = Query(1, ge=1, le=168)):
    """Get recent detections for dashboard polling."""
    db = get_db()
    since = datetime.utcnow() - timedelta(hours=hours)
    cursor = db["detections"].find(
        {"timestamp": {"$gte": since}, "is_representative": True}
    ).sort("timestamp", -1).limit(50)

    items = []
    async for doc in cursor:
        doc["_id"] = str(doc["_id"])
        items.append(doc)

    return {"items": items, "total": len(items)}


@router.delete("/all")
async def delete_all_detections():
    """Delete all detections and upload sessions from the database."""
    db = get_db()
    det_result = await db["detections"].delete_many({})
    sess_result = await db["upload_sessions"].delete_many({})
    return {
        "deleted": True,
        "detections_deleted": det_result.deleted_count,
        "sessions_deleted": sess_result.deleted_count
    }


@router.delete("/{detection_id}")
async def delete_detection(detection_id: str):
    """Delete a single detection by ID."""
    db = get_db()
    try:
        result = await db["detections"].delete_one({"_id": ObjectId(detection_id)})
    except Exception:
        raise HTTPException(status_code=400, detail="Invalid detection ID")

    if result.deleted_count == 0:
        raise HTTPException(status_code=404, detail="Detection not found")

    return {"deleted": True, "id": detection_id}


@router.get("/frame")
async def get_frame_detections(
    session_id: str = Query(..., description="Session ID"),
    frame_number: int = Query(..., description="Frame number"),
    limit: int = Query(500, ge=1, le=1000),
):
    """
    Return ALL individual detection documents from a specific session + frame.
    Used by the frontend modal to position hover tooltips over each bird's bbox.
    """
    db = get_db()
    cursor = db["detections"].find(
        {"session_id": session_id, "frame_number": frame_number}
    ).sort("bird_id", 1).limit(limit)

    items = []
    async for doc in cursor:
        doc["_id"] = str(doc["_id"])
        items.append(doc)

    return items


@router.get("/by-frame")
async def detections_by_frame(
    session_id: str | None = None,
    skip: int = Query(0, ge=0),
    limit: int = Query(20, ge=1, le=100),
):
    """Group detections by frame for 'Frame View'."""
    db = get_db()
    
    match_stage = {}
    if session_id:
        match_stage["session_id"] = session_id
        
    pipeline = []
    if match_stage:
        pipeline.append({"$match": match_stage})
        
    pipeline.extend([
        {"$group": {
            "_id": {
                "session_id": "$session_id",
                "frame_number": "$frame_number"
            },
            "session_id": {"$first": "$session_id"},
            "frame_number": {"$first": "$frame_number"},
            "image_path": {"$first": "$image_path"},
            "timestamp": {"$first": "$timestamp"},
            "bird_count": {"$sum": 1},
            "species_names": {"$push": "$species_name"}
        }},
        {"$sort": {"timestamp": -1}},
        {"$skip": skip},
        {"$limit": limit}
    ])
    
    frames = []
    async for doc in db["detections"].aggregate(pipeline):
        # Build species summary
        summary = {}
        for name in doc.get("species_names", []):
            summary[name] = summary.get(name, 0) + 1
        
        frames.append({
            "session_id": doc["session_id"],
            "frame_number": doc["frame_number"],
            "image_path": doc["image_path"],
            "timestamp": doc["timestamp"],
            "bird_count": doc["bird_count"],
            "species_summary": summary,
        })
        
    return frames


@router.get("/grouped")
async def grouped_detections(
    session_id: Optional[str] = None,
    species_name: Optional[str] = None,
    behaviour: Optional[str] = None,
    priority_only: bool = False,
    date_from: Optional[str] = None,
    date_to: Optional[str] = None,
    skip: int = Query(0, ge=0),
    limit: int = Query(50, ge=1, le=200),
):
    """Group detections by (session_id, frame_number, species_name).
    Returns one row per unique species per frame."""
    db = get_db()

    match_filter: dict = {}
    if session_id:
        match_filter["session_id"] = session_id
    if species_name:
        match_filter["species_name"] = {"$regex": species_name, "$options": "i"}  # Match partial name
    if behaviour:
        match_filter["behaviour"] = behaviour
    if priority_only:
        match_filter["is_priority_species"] = True
    if date_from:
        match_filter.setdefault("timestamp", {})["$gte"] = datetime.fromisoformat(date_from)
    if date_to:
        match_filter.setdefault("timestamp", {})["$lte"] = datetime.fromisoformat(date_to)

    pipeline: list[dict] = []
    if match_filter:
        pipeline.append({"$match": match_filter})

    pipeline.extend([
        {"$group": {
            "_id": {
                "session_id": "$session_id",
                "frame_number": "$frame_number",
                "species_name": "$species_name",
            },
            "count": {"$sum": 1},
            "image_path": {"$first": "$image_path"},
            "session_id": {"$first": "$session_id"},
            "frame_number": {"$first": "$frame_number"},
            "species_name": {"$first": "$species_name"},
            "species_code": {"$first": "$species_code"},
            "family": {"$first": "$family"},
            "is_priority_species": {"$first": "$is_priority_species"},
            "timestamp": {"$first": "$timestamp"},
            "zone": {"$first": "$zone"},
            "behaviours": {"$addToSet": "$behaviour"},
            "avg_confidence": {"$avg": "$combined_confidence"},
            "max_confidence": {"$max": "$combined_confidence"},
        }},
        {"$sort": {"timestamp": -1}},
        {"$skip": skip},
        {"$limit": limit},
    ])

    items = []
    async for doc in db["detections"].aggregate(pipeline):
        items.append({
            "session_id": doc["session_id"],
            "frame_number": doc["frame_number"],
            "species_name": doc["species_name"],
            "species_code": doc.get("species_code", ""),
            "family": doc.get("family", ""),
            "is_priority_species": doc.get("is_priority_species", False),
            "count": doc["count"],
            "image_path": doc.get("image_path", ""),
            "timestamp": doc.get("timestamp"),
            "zone": doc.get("zone", "ujani_dam"),
            "behaviours": doc.get("behaviours", []),
            "avg_confidence": round(doc.get("avg_confidence", 0), 4),
            "max_confidence": round(doc.get("max_confidence", 0), 4),
        })

    return items


@router.get("/grouped/count")
async def grouped_detections_count(
    session_id: Optional[str] = None,
    species_name: Optional[str] = None,
    behaviour: Optional[str] = None,
    priority_only: bool = False,
    date_from: Optional[str] = None,
    date_to: Optional[str] = None,
):
    """Count total grouped rows (unique species per frame)."""
    db = get_db()

    match_filter: dict = {}
    if session_id:
        match_filter["session_id"] = session_id
    if species_name:
        match_filter["species_name"] = {"$regex": species_name, "$options": "i"}
    if behaviour:
        match_filter["behaviour"] = behaviour
    if priority_only:
        match_filter["is_priority_species"] = True
    if date_from:
        match_filter.setdefault("timestamp", {})["$gte"] = datetime.fromisoformat(date_from)
    if date_to:
        match_filter.setdefault("timestamp", {})["$lte"] = datetime.fromisoformat(date_to)

    pipeline: list[dict] = []
    if match_filter:
        pipeline.append({"$match": match_filter})

    pipeline.extend([
        {"$group": {
            "_id": {
                "session_id": "$session_id",
                "frame_number": "$frame_number",
                "species_name": "$species_name",
            },
        }},
        {"$count": "total"},
    ])

    result = await db["detections"].aggregate(pipeline).to_list(length=1)
    total = result[0]["total"] if result else 0
    return {"total": total}


@router.delete("/grouped/delete")
async def delete_grouped_detections(
    session_id: str = Query(...),
    frame_number: int = Query(...),
    species_name: str = Query(...)
):
    """Delete all detections in a specific frame for a specific species."""
    db = get_db()
    result = await db["detections"].delete_many({
        "session_id": session_id,
        "frame_number": frame_number,
        "species_name": species_name
    })
    if result.deleted_count == 0:
        raise HTTPException(status_code=404, detail="No matching detections found")
    return {"message": f"Deleted {result.deleted_count} detections", "deleted_count": result.deleted_count}


@router.get("/export/excel")
async def export_excel(
    session_id: str = Query(..., description="Session ID to export"),
    frame_number: Optional[int] = None,
):
    """Export detections as a styled Excel workbook with Summary + All Detections sheets."""
    from openpyxl import Workbook
    from openpyxl.styles import PatternFill, Font, Alignment
    from openpyxl.utils import get_column_letter

    db = get_db()

    # 1. Build MongoDB query
    query: dict = {"session_id": session_id}
    if frame_number is not None:
        query["frame_number"] = frame_number

    # 2. Fetch all detections
    detections = await db["detections"].find(query).sort(
        [("frame_number", 1), ("species_name", 1)]
    ).to_list(length=10000)

    if not detections:
        raise HTTPException(status_code=404, detail="No detections found for this session")

    # 3. Build workbook
    wb = Workbook()

    # ── Styles ──
    header_fill = PatternFill("solid", fgColor="1a4d2e")
    header_font = Font(bold=True, color="FFFFFF", size=11)
    priority_fill = PatternFill("solid", fgColor="fef3c7")
    even_fill = PatternFill("solid", fgColor="e8f5e9")
    odd_fill = PatternFill("solid", fgColor="FFFFFF")

    # ── Sheet 1: Summary ──
    ws1 = wb.active
    ws1.title = "Summary"
    ws1.sheet_properties.tabColor = "1a4d2e"

    headers1 = [
        "Species Name", "Count", "Avg Confidence", "Max Confidence",
        "Behaviours Seen", "Zone", "Timestamp", "Frame", "Is Priority",
    ]
    for col, h in enumerate(headers1, 1):
        cell = ws1.cell(row=1, column=col, value=h)
        cell.fill = header_fill
        cell.font = header_font
        cell.alignment = Alignment(horizontal="center")

    # Group detections by (frame_number, species_name)
    groups: dict[tuple, list] = defaultdict(list)
    for d in detections:
        key = (d.get("frame_number", 0), d.get("species_name", "Unknown"))
        groups[key].append(d)

    row_num = 2
    for (frame_num, species_name), dets in sorted(groups.items()):
        confs = [d.get("combined_confidence", 0) for d in dets]
        behaviours = sorted(set(d.get("behaviour", "") for d in dets))
        is_priority = dets[0].get("is_priority_species", False)
        timestamp = dets[0].get("timestamp", "")

        row_data = [
            species_name,
            len(dets),
            f"{sum(confs) / len(confs):.0%}" if confs else "0%",
            f"{max(confs):.0%}" if confs else "0%",
            ", ".join(behaviours),
            dets[0].get("zone", "ujani_dam"),
            str(timestamp)[:19] if timestamp else "",
            frame_num,
            "YES ★" if is_priority else "No",
        ]

        fill_color = priority_fill if is_priority else (
            even_fill if row_num % 2 == 0 else odd_fill
        )

        for col, val in enumerate(row_data, 1):
            cell = ws1.cell(row=row_num, column=col, value=val)
            cell.fill = fill_color
            cell.alignment = Alignment(horizontal="center")
        row_num += 1

    # ── Sheet 2: All Detections ──
    ws2 = wb.create_sheet("All Detections")
    ws2.sheet_properties.tabColor = "888888"

    headers2 = [
        "Frame", "Bird ID", "Species Name", "Species Conf",
        "Behaviour", "Behav Conf", "YOLO Conf", "Fused Conf",
        "Timestamp", "Zone",
        "BBox x1", "BBox y1", "BBox x2", "BBox y2",
    ]
    for col, h in enumerate(headers2, 1):
        cell = ws2.cell(row=1, column=col, value=h)
        cell.fill = header_fill
        cell.font = header_font
        cell.alignment = Alignment(horizontal="center")

    for r, d in enumerate(detections, 2):
        bbox = d.get("bbox", [0, 0, 0, 0])
        is_pri = d.get("is_priority_species", False)
        row_fill = priority_fill if is_pri else (
            even_fill if r % 2 == 0 else odd_fill
        )
        row_data2 = [
            d.get("frame_number", 0),
            d.get("bird_id", 0),
            d.get("species_name", ""),
            f"{d.get('species_confidence', 0):.0%}",
            d.get("behaviour", ""),
            f"{d.get('behaviour_confidence', 0):.0%}",
            f"{d.get('yolo_confidence', 0):.0%}",
            f"{d.get('combined_confidence', 0):.0%}",
            str(d.get("timestamp", ""))[:19],
            d.get("zone", "ujani_dam"),
            bbox[0] if len(bbox) > 0 else 0,
            bbox[1] if len(bbox) > 1 else 0,
            bbox[2] if len(bbox) > 2 else 0,
            bbox[3] if len(bbox) > 3 else 0,
        ]
        for col, val in enumerate(row_data2, 1):
            cell = ws2.cell(row=r, column=col, value=val)
            cell.fill = row_fill

    # ── Auto-fit columns ──
    for ws in [ws1, ws2]:
        for col_cells in ws.columns:
            max_len = max(
                (len(str(cell.value)) for cell in col_cells if cell.value),
                default=10,
            )
            col_letter = get_column_letter(col_cells[0].column)
            ws.column_dimensions[col_letter].width = min(max_len + 4, 40)

    # 4. Save to buffer and return
    buf = io.BytesIO()
    wb.save(buf)
    buf.seek(0)

    fname = f"PakshiDrishti_{session_id[:8]}"
    fname += f"_frame{frame_number}" if frame_number is not None else "_all"
    fname += ".xlsx"

    return StreamingResponse(
        buf,
        media_type="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        headers={"Content-Disposition": f'attachment; filename="{fname}"'},
    )
