"""
In-process job store backed by a dict.

In production, swap this for a Redis/Celery implementation:
  - Replace JobStore with a Celery task + Redis result backend
  - job_id -> Celery task ID
  - get_job() -> AsyncResult.get()

The interface is intentionally thin so the swap is mechanical.
"""

import asyncio
import threading
import time
from datetime import datetime, timezone
from typing import Callable
from uuid import UUID, uuid4

import structlog

from app.models.schemas import JobResponse, JobStatus, TranscriptionResult

log = structlog.get_logger(__name__)


class JobStore:
    def __init__(self, ttl_seconds: int = 3600) -> None:
        self._jobs: dict[UUID, JobResponse] = {}
        self._lock = threading.Lock()
        self._ttl = ttl_seconds

    def create_job(self, file_name: str, file_size_bytes: int) -> JobResponse:
        job = JobResponse(
            job_id=uuid4(),
            status=JobStatus.PENDING,
            created_at=datetime.now(timezone.utc),
            updated_at=datetime.now(timezone.utc),
            file_name=file_name,
            file_size_bytes=file_size_bytes,
        )
        with self._lock:
            self._jobs[job.job_id] = job
        log.info("job_created", job_id=str(job.job_id))
        return job

    def get_job(self, job_id: UUID) -> JobResponse | None:
        with self._lock:
            return self._jobs.get(job_id)

    def update_status(
        self,
        job_id: UUID,
        status: JobStatus,
        progress: float | None = None,
        result: TranscriptionResult | None = None,
        error: str | None = None,
    ) -> None:
        with self._lock:
            job = self._jobs.get(job_id)
            if job is None:
                return
            job.status = status
            job.updated_at = datetime.now(timezone.utc)
            if progress is not None:
                job.progress_percent = progress
            if result is not None:
                job.result = result
                job.duration_hint_seconds = result.duration
            if error is not None:
                job.error = error

    def evict_expired(self) -> int:
        """Remove jobs older than TTL. Call periodically from a background task."""
        cutoff = time.time() - self._ttl
        evicted = 0
        with self._lock:
            expired = [
                jid for jid, job in self._jobs.items()
                if job.status in (JobStatus.COMPLETED, JobStatus.FAILED)
                and job.updated_at.timestamp() < cutoff
            ]
            for jid in expired:
                del self._jobs[jid]
                evicted += 1
        if evicted:
            log.info("jobs_evicted", count=evicted)
        return evicted
