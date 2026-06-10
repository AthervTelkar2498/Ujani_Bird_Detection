"""
PakshiDrishti v1.3 — Async MongoDB connection (Motor)
Raises ConnectionError on startup failure per error-handling contract.
"""

import logging
from motor.motor_asyncio import AsyncIOMotorClient  # type: ignore
from pymongo import ASCENDING, DESCENDING  # type: ignore
from backend.config import MONGO_URI, DB_NAME

logger = logging.getLogger(__name__)

client: AsyncIOMotorClient | None = None
db = None


async def connect_db() -> None:
    """Connect to MongoDB. Raises ConnectionError on failure."""
    global client, db
    try:
        client = AsyncIOMotorClient(MONGO_URI, serverSelectionTimeoutMS=5000)
        # Force a connection attempt to verify server is reachable
        await client.admin.command("ping")
        db = client[DB_NAME]
        logger.info("MongoDB connected — database: %s", DB_NAME)
        await _create_indexes()
        # Run startup migration to ensure historical counts align
        await migrate_representative_detections()
    except Exception as e:
        logger.critical("MongoDB connection failed at %s: %s", MONGO_URI, e)
        raise ConnectionError(f"MongoDB connection failed at {MONGO_URI}: {e}") from e


async def _create_indexes() -> None:
    """Create indexes for all collections."""
    # detections
    det = db["detections"]
    await det.create_index([("timestamp", DESCENDING)])
    await det.create_index("species_name")
    await det.create_index("behaviour")
    await det.create_index("is_priority_species")
    await det.create_index("session_id")
    await det.create_index("is_representative")

    # upload_sessions
    sess = db["upload_sessions"]
    await sess.create_index("session_id", unique=True)
    await sess.create_index("status")

    # species_registry
    sp = db["species_registry"]
    await sp.create_index("code", unique=True)

    logger.info("MongoDB indexes created")


async def migrate_representative_detections() -> None:
    """Migrate historical data to mark representative detections."""
    global db
    if db is None:
        return

    sessions_col = db["upload_sessions"]
    detections_col = db["detections"]

    # Find all completed sessions
    cursor = sessions_col.find({"status": "done"})
    async for s in cursor:
        session_id = s.get("session_id")
        file_type = s.get("file_type", "image")
        estimated_birds = s.get("estimated_birds", 0)

        # Check if this session already has any representative detections
        has_rep = await detections_col.find_one({"session_id": session_id, "is_representative": True})
        if has_rep:
            continue

        if file_type == "image":
            # For images, all detections of this session are representative
            res = await detections_col.update_many(
                {"session_id": session_id},
                {"$set": {"is_representative": True}}
            )
            logger.info("Migrated image session %s: marked %d detections as representative", session_id, res.modified_count)
        else:
            # For videos, find the frame number with count closest to estimated_birds
            pipeline = [
                {"$match": {"session_id": session_id}},
                {"$group": {"_id": "$frame_number", "count": {"$sum": 1}}}
            ]
            frames = []
            async for f in detections_col.aggregate(pipeline):
                frames.append((f["_id"], f["count"]))

            if not frames:
                continue

            # Find frame with count closest to estimated_birds
            best_frame_num, best_count = min(
                frames,
                key=lambda item: abs(item[1] - estimated_birds)
            )

            res = await detections_col.update_many(
                {"session_id": session_id, "frame_number": best_frame_num},
                {"$set": {"is_representative": True}}
            )
            logger.info("Migrated video session %s: marked %d detections in frame %d as representative (est count %d, actual %d)", 
                        session_id, res.modified_count, best_frame_num, estimated_birds, best_count)


async def close_db() -> None:
    """Close the MongoDB connection."""
    global client
    if client:
        client.close()
        logger.info("MongoDB connection closed")


def get_db():
    """Return the database instance."""
    if db is None:
        raise ConnectionError("Database not initialised. Call connect_db() first.")
    return db
