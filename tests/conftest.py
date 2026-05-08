"""
Shared fixtures for the test suite.

Audio generation uses the stdlib `wave` module — no external dependencies
needed at collection time and no API calls are made during tests.
"""

import io
import math
import struct
import wave
from pathlib import Path
from unittest.mock import MagicMock

import pytest
from fastapi.testclient import TestClient

from app.core.config import Settings
from app.models.schemas import (
    JobStatus,
    TranscriptionResult,
    TranscriptionSegment,
)
from app.services.transcription_service import TranscriptionService
from app.workers.job_store import JobStore


# ---------------------------------------------------------------------------
# Settings override for tests
# ---------------------------------------------------------------------------

@pytest.fixture
def test_settings(tmp_path: Path) -> Settings:
    return Settings(
        deepgram_api_key="test-key-not-real",
        deepgram_model="nova-2",
        sync_duration_limit_ms=60_000,
        upload_dir=tmp_path / "uploads",
    )


# ---------------------------------------------------------------------------
# Synthetic audio helpers
# ---------------------------------------------------------------------------

def _sine_wave_bytes(
    duration_s: float = 2.0,
    frequency_hz: float = 440.0,
    sample_rate: int = 44100,
    channels: int = 1,
) -> bytes:
    n_samples = int(duration_s * sample_rate)
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(channels)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        for i in range(n_samples):
            value = int(32767 * math.sin(2 * math.pi * frequency_hz * i / sample_rate))
            wf.writeframes(struct.pack("<h", value))
    return buf.getvalue()


@pytest.fixture
def short_wav_file(tmp_path: Path) -> Path:
    p = tmp_path / "short.wav"
    p.write_bytes(_sine_wave_bytes(duration_s=2.0))
    return p


@pytest.fixture
def stereo_wav_file(tmp_path: Path) -> Path:
    p = tmp_path / "stereo.wav"
    p.write_bytes(_sine_wave_bytes(duration_s=2.0, channels=2))
    return p


# ---------------------------------------------------------------------------
# Shared mock result
# ---------------------------------------------------------------------------

MOCK_RESULT = TranscriptionResult(
    language="en",
    language_probability=0.99,
    duration=2.0,
    segments=[
        TranscriptionSegment(id=0, start=0.0, end=1.0, text="Hello world"),
        TranscriptionSegment(id=1, start=1.0, end=2.0, text="This is a test"),
    ],
    full_text="Hello world This is a test",
    processing_time_seconds=0.5,
)


@pytest.fixture
def mock_transcription_service(test_settings: Settings) -> TranscriptionService:
    service = MagicMock(spec=TranscriptionService)
    service.is_ready = True
    service.device = "deepgram-api"
    service.transcribe.return_value = MOCK_RESULT
    return service


@pytest.fixture
def job_store(test_settings: Settings) -> JobStore:
    return JobStore(ttl_seconds=60)


# ---------------------------------------------------------------------------
# FastAPI test client
# ---------------------------------------------------------------------------

@pytest.fixture
def client(
    mock_transcription_service: TranscriptionService,
    job_store: JobStore,
    test_settings: Settings,
) -> TestClient:
    import app.main as app_module
    from app.main import app
    from app.api.routes import transcription as t_router
    from app.api.routes import health as h_router
    from app.core.config import get_settings

    # Replace module-level singletons before lifespan runs
    original_service = app_module.transcription_service
    original_store = app_module.job_store
    app_module.transcription_service = mock_transcription_service
    app_module.job_store = job_store

    app.dependency_overrides[get_settings] = lambda: test_settings
    app.dependency_overrides[t_router.get_transcription_service] = lambda: mock_transcription_service
    app.dependency_overrides[t_router.get_job_store] = lambda: job_store
    app.dependency_overrides[h_router.get_transcription_service] = lambda: mock_transcription_service

    with TestClient(app, raise_server_exceptions=True) as c:
        yield c

    app.dependency_overrides.clear()
    app_module.transcription_service = original_service
    app_module.job_store = original_store
