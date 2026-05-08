import asyncio
import shutil
import time
import uuid
from pathlib import Path
from typing import Annotated

import structlog
from fastapi import APIRouter, BackgroundTasks, Depends, File, Form, HTTPException, UploadFile, status
from fastapi.responses import JSONResponse

from app.core.config import Settings, get_settings
from app.models.schemas import JobResponse, JobStatus, TranscriptionRequest, TranscriptionResult
from app.services.audio_processor import AudioProcessingError, UnsupportedFormatError, FileTooLargeError
from app.services.transcription_service import TranscriptionService
from app.workers.job_store import JobStore

_MAX_RETRIES = 3
_RETRY_BASE_DELAY = 2.0   # seconds; doubles each attempt (2s, 4s, 8s)

log = structlog.get_logger(__name__)

router = APIRouter(prefix="/transcription", tags=["transcription"])


# ---------------------------------------------------------------------------
# Dependency providers — replaced in tests via app.dependency_overrides
# ---------------------------------------------------------------------------

def get_transcription_service() -> TranscriptionService:  # pragma: no cover
    from app.main import transcription_service
    return transcription_service


def get_job_store() -> JobStore:  # pragma: no cover
    from app.main import job_store
    return job_store


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------

@router.post(
    "/sync",
    response_model=TranscriptionResult,
    summary="Transcribe a short audio file synchronously (≤5 min)",
)
async def transcribe_sync(
    file: Annotated[UploadFile, File(description="Audio file (WAV, MP3, MP4, M4A, OGG, FLAC, WEBM, AAC, OPUS, WMA)")],
    language: Annotated[str | None, Form()] = None,
    word_timestamps: Annotated[bool, Form()] = False,
    model: Annotated[str | None, Form()] = None,
    settings: Settings = Depends(get_settings),
    service: TranscriptionService = Depends(get_transcription_service),
):
    saved_path = await _save_upload(file, settings)
    try:
        result = await asyncio.get_event_loop().run_in_executor(
            None,
            lambda: service.transcribe(
                saved_path,
                language=language,
                word_timestamps=word_timestamps,
                model_override=model,
            ),
        )

        if result.duration > settings.sync_duration_limit_ms / 1000:
            log.warning(
                "sync_endpoint_used_for_long_audio",
                duration_s=result.duration,
                file=file.filename,
            )

        return result
    except (UnsupportedFormatError, FileTooLargeError) as exc:
        raise HTTPException(status_code=status.HTTP_422_UNPROCESSABLE_ENTITY, detail=str(exc))
    except AudioProcessingError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc))
    except Exception as exc:
        log.exception("sync_transcription_error", error=str(exc))
        raise HTTPException(status_code=status.HTTP_500_INTERNAL_SERVER_ERROR, detail="Transcription failed")
    finally:
        saved_path.unlink(missing_ok=True)


@router.post(
    "/async",
    response_model=JobResponse,
    status_code=status.HTTP_202_ACCEPTED,
    summary="Submit a long audio file for async transcription",
)
async def transcribe_async(
    background_tasks: BackgroundTasks,
    file: Annotated[UploadFile, File()],
    language: Annotated[str | None, Form()] = None,
    word_timestamps: Annotated[bool, Form()] = False,
    model: Annotated[str | None, Form()] = None,
    settings: Settings = Depends(get_settings),
    service: TranscriptionService = Depends(get_transcription_service),
    store: JobStore = Depends(get_job_store),
):
    file_size = _get_content_length(file)
    if file_size and file_size > settings.max_file_size_bytes:
        raise HTTPException(
            status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
            detail=f"File too large. Max {settings.max_file_size_bytes // (1024*1024)} MB",
        )

    saved_path = await _save_upload(file, settings)
    job = store.create_job(file_name=file.filename or "unknown", file_size_bytes=saved_path.stat().st_size)

    background_tasks.add_task(
        _run_transcription_job,
        job_id=job.job_id,
        file_path=saved_path,
        language=language,
        word_timestamps=word_timestamps,
        model_override=model,
        service=service,
        store=store,
    )

    log.info("async_job_submitted", job_id=str(job.job_id), file=file.filename)
    return job


@router.get(
    "/jobs/{job_id}",
    response_model=JobResponse,
    summary="Poll async job status and retrieve result when complete",
)
async def get_job(
    job_id: uuid.UUID,
    store: JobStore = Depends(get_job_store),
):
    job = store.get_job(job_id)
    if job is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Job not found")
    return job


@router.delete(
    "/jobs/{job_id}",
    status_code=status.HTTP_204_NO_CONTENT,
    summary="Delete a job record",
)
async def delete_job(
    job_id: uuid.UUID,
    store: JobStore = Depends(get_job_store),
):
    job = store.get_job(job_id)
    if job is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Job not found")
    if job.status == JobStatus.PROCESSING:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="Cannot delete a job that is currently processing",
        )
    with store._lock:
        del store._jobs[job_id]


# ---------------------------------------------------------------------------
# Background task
# ---------------------------------------------------------------------------

def _run_transcription_job(
    job_id: uuid.UUID,
    file_path: Path,
    language: str | None,
    word_timestamps: bool,
    model_override: str | None,
    service: TranscriptionService,
    store: JobStore,
) -> None:
    store.update_status(job_id, JobStatus.PROCESSING, progress=0.0)
    log.info("job_started", job_id=str(job_id))

    last_exc: Exception | None = None

    for attempt in range(1, _MAX_RETRIES + 1):
        try:
            def _progress(pct: float):
                store.update_status(job_id, JobStatus.PROCESSING, progress=pct)

            result = service.transcribe(
                file_path,
                language=language,
                word_timestamps=word_timestamps,
                model_override=model_override,
                progress_callback=_progress,
            )
            store.update_status(job_id, JobStatus.COMPLETED, progress=100.0, result=result)
            log.info("job_completed", job_id=str(job_id), segments=len(result.segments), attempt=attempt)
            file_path.unlink(missing_ok=True)
            return

        except Exception as exc:
            last_exc = exc
            if attempt < _MAX_RETRIES:
                delay = _RETRY_BASE_DELAY * (2 ** (attempt - 1))   # 2s, 4s, 8s
                log.warning(
                    "job_attempt_failed_retrying",
                    job_id=str(job_id),
                    attempt=attempt,
                    retry_in_seconds=delay,
                    error=str(exc),
                )
                time.sleep(delay)
            else:
                log.exception("job_failed_all_retries", job_id=str(job_id), attempts=_MAX_RETRIES, error=str(exc))

    store.update_status(job_id, JobStatus.FAILED, error=str(last_exc))
    file_path.unlink(missing_ok=True)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

async def _save_upload(file: UploadFile, settings: Settings) -> Path:
    settings.upload_dir.mkdir(parents=True, exist_ok=True)
    suffix = Path(file.filename or "audio").suffix or ".bin"
    dest = settings.upload_dir / f"{uuid.uuid4().hex}{suffix}"
    try:
        with dest.open("wb") as f:
            shutil.copyfileobj(file.file, f)
    except Exception as exc:
        dest.unlink(missing_ok=True)
        raise HTTPException(status_code=status.HTTP_500_INTERNAL_SERVER_ERROR, detail=f"Failed to save file: {exc}")
    return dest


def _get_content_length(file: UploadFile) -> int | None:
    try:
        return file.size
    except AttributeError:
        return None
