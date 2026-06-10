"""
PakshiDrishti v1.3 — FastAPI Application Entry Point
Loads YOLOv8 + PakshiBirdNet at startup via lifespan.
"""
# Reload trigger 2
import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request  # type: ignore
from fastapi.middleware.cors import CORSMiddleware  # type: ignore
from fastapi.responses import JSONResponse  # type: ignore
from fastapi.staticfiles import StaticFiles  # type: ignore

from backend.config import CORS_ORIGIN, BACKEND_PORT, OUTPUT_DIR
from backend.database import connect_db, close_db

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)-8s %(name)s — %(message)s",
)
logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Startup: connect DB + load models. Shutdown: close DB."""
    # ── STARTUP ──
    logger.info("PakshiDrishti v1.3 starting...")

    # 1. MongoDB (CRITICAL — must succeed)
    await connect_db()

    # 2. Load BirdDetector (YOLO + PakshiBirdNet)
    try:
        from backend.ai.detector import BirdDetector
        app.state.detector = BirdDetector()
        logger.info("BirdDetector loaded successfully")
    except FileNotFoundError as e:
        logger.warning("YOLO weights not found: %s — detector disabled, app will still run", e)
        app.state.detector = None
    except Exception as e:
        logger.warning("BirdDetector load error (non-fatal): %s", e)
        app.state.detector = None

    logger.info("PakshiDrishti v1.3 ready — port %d", BACKEND_PORT)

    yield

    # ── SHUTDOWN ──
    await close_db()
    logger.info("PakshiDrishti shut down")


# ── Create app ──
app = FastAPI(
    title="PakshiDrishti API",
    description="Ujani Dam Bird Intelligence System — v1.3",
    version="1.3.0",
    lifespan=lifespan,
)

# ── CORS ──
app.add_middleware(
    CORSMiddleware,
    allow_origins=[CORS_ORIGIN],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ── Static files (annotated output images) ──
app.mount("/static", StaticFiles(directory=str(OUTPUT_DIR)), name="static")

# ── Routers ──
from backend.routers import upload, detections, stats, species  # noqa: E402

app.include_router(upload.router)
app.include_router(detections.router)
app.include_router(stats.router)
app.include_router(species.router)


# ── Global exception handler ──
@app.exception_handler(Exception)
async def global_exception_handler(request: Request, exc: Exception):
    logger.error("Unhandled error: %s %s — %s", request.method, request.url.path, exc)
    return JSONResponse(
        status_code=500,
        content={"detail": "Internal server error"},
    )


# ── Health check ──
@app.get("/health")
async def health():
    return {
        "status": "ok",
        "version": "1.3.0",
        "detector_loaded": hasattr(app.state, "detector") and app.state.detector is not None,
    }


@app.get("/")
async def root():
    return {
        "project": "PakshiDrishti",
        "version": "1.3.0",
        "description": "Ujani Dam Bird Intelligence System",
        "docs": "/docs",
    }


if __name__ == "__main__":
    import uvicorn  # type: ignore
    uvicorn.run("backend.main:app", host="0.0.0.0", port=BACKEND_PORT, reload=True)
