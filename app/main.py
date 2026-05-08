import asyncio
import contextlib
from contextlib import asynccontextmanager

import structlog
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.middleware.gzip import GZipMiddleware

from app.api.routes import health as health_router
from app.api.routes import transcription as transcription_router
from app.core.config import get_settings
from app.core.logging_config import configure_logging
from app.services.transcription_service import TranscriptionService
from app.workers.job_store import JobStore

settings = get_settings()
configure_logging(environment=settings.environment, debug=settings.debug)
log = structlog.get_logger(__name__)

transcription_service = TranscriptionService(settings)
job_store = JobStore(ttl_seconds=settings.job_ttl_seconds)


@asynccontextmanager
async def lifespan(app: FastAPI):
    log.info("service_starting", env=settings.environment, model=settings.deepgram_model)
    settings.upload_dir.mkdir(parents=True, exist_ok=True)

    # Initialize Deepgram client (validates API key is set, warms connection pool)
    loop = asyncio.get_event_loop()
    await loop.run_in_executor(None, transcription_service.initialize)

    eviction_task = asyncio.create_task(_evict_loop())

    log.info("service_ready")
    yield

    eviction_task.cancel()
    with contextlib.suppress(asyncio.CancelledError):
        await eviction_task
    log.info("service_stopped")


app = FastAPI(
    title=settings.app_name,
    version=settings.app_version,
    description=(
        "Production-grade speech-to-text service powered by Deepgram. "
        "Supports WAV, MP3, MP4, M4A, OGG, FLAC, WEBM, AAC, OPUS, WMA. "
        "Returns per-utterance segments with timestamps."
    ),
    lifespan=lifespan,
    docs_url="/docs",
    redoc_url="/redoc",
)

app.add_middleware(GZipMiddleware, minimum_size=1000)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"] if settings.environment != "production" else [],
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(health_router.router)
app.include_router(transcription_router.router, prefix="/api/v1")


async def _evict_loop() -> None:
    while True:
        await asyncio.sleep(300)
        job_store.evict_expired()
