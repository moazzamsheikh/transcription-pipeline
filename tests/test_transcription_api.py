"""Integration tests for the FastAPI endpoints."""

import io
import time
from pathlib import Path
from unittest.mock import patch

import pytest

from app.models.schemas import JobStatus
from app.services.audio_processor import UnsupportedFormatError


class TestHealthEndpoint:
    def test_health_returns_ok(self, client):
        resp = client.get("/health")
        assert resp.status_code == 200
        data = resp.json()
        assert data["status"] == "ok"
        assert data["model_loaded"] is True


class TestSyncTranscription:
    def test_transcribes_wav_file(self, client, short_wav_file):
        with open(short_wav_file, "rb") as f:
            resp = client.post(
                "/api/v1/transcription/sync",
                files={"file": ("test.wav", f, "audio/wav")},
            )
        assert resp.status_code == 200
        data = resp.json()
        assert data["language"] == "en"
        assert len(data["segments"]) == 2
        assert data["full_text"] == "Hello world This is a test"
        assert "processing_time_seconds" in data

    def test_segment_timestamps_present(self, client, short_wav_file):
        with open(short_wav_file, "rb") as f:
            resp = client.post(
                "/api/v1/transcription/sync",
                files={"file": ("test.wav", f, "audio/wav")},
            )
        segments = resp.json()["segments"]
        for seg in segments:
            assert "start" in seg
            assert "end" in seg
            assert seg["end"] >= seg["start"]

    def test_rejects_unsupported_format(self, client, mock_transcription_service, tmp_path):
        mock_transcription_service.transcribe.side_effect = UnsupportedFormatError("Format 'xyz' not supported")
        fake = tmp_path / "audio.xyz"
        fake.write_bytes(b"fake")
        with open(fake, "rb") as f:
            resp = client.post(
                "/api/v1/transcription/sync",
                files={"file": ("audio.xyz", f, "application/octet-stream")},
            )
        assert resp.status_code == 422

    def test_language_parameter_passed_through(self, client, short_wav_file, mock_transcription_service):
        with open(short_wav_file, "rb") as f:
            client.post(
                "/api/v1/transcription/sync",
                files={"file": ("test.wav", f, "audio/wav")},
                data={"language": "fr"},
            )
        call_kwargs = mock_transcription_service.transcribe.call_args
        assert call_kwargs.kwargs["language"] == "fr"

    def test_word_timestamps_parameter(self, client, short_wav_file, mock_transcription_service):
        with open(short_wav_file, "rb") as f:
            client.post(
                "/api/v1/transcription/sync",
                files={"file": ("test.wav", f, "audio/wav")},
                data={"word_timestamps": "true"},
            )
        call_kwargs = mock_transcription_service.transcribe.call_args
        assert call_kwargs.kwargs["word_timestamps"] is True


class TestAsyncTranscription:
    def test_submit_returns_202_with_job_id(self, client, short_wav_file):
        with open(short_wav_file, "rb") as f:
            resp = client.post(
                "/api/v1/transcription/async",
                files={"file": ("test.wav", f, "audio/wav")},
            )
        assert resp.status_code == 202
        data = resp.json()
        assert "job_id" in data
        assert data["status"] in ("pending", "processing", "completed")

    def test_poll_job_not_found(self, client):
        resp = client.get("/api/v1/transcription/jobs/00000000-0000-0000-0000-000000000000")
        assert resp.status_code == 404

    def test_full_async_lifecycle(self, client, short_wav_file):
        with open(short_wav_file, "rb") as f:
            submit_resp = client.post(
                "/api/v1/transcription/async",
                files={"file": ("test.wav", f, "audio/wav")},
            )
        assert submit_resp.status_code == 202
        job_id = submit_resp.json()["job_id"]

        # Poll until done (background task runs synchronously in TestClient)
        for _ in range(10):
            poll_resp = client.get(f"/api/v1/transcription/jobs/{job_id}")
            assert poll_resp.status_code == 200
            if poll_resp.json()["status"] in ("completed", "failed"):
                break
            time.sleep(0.1)

        final = poll_resp.json()
        assert final["status"] == "completed"
        assert final["result"] is not None
        assert final["result"]["full_text"] == "Hello world This is a test"

    def test_delete_completed_job(self, client, short_wav_file):
        with open(short_wav_file, "rb") as f:
            submit_resp = client.post(
                "/api/v1/transcription/async",
                files={"file": ("test.wav", f, "audio/wav")},
            )
        job_id = submit_resp.json()["job_id"]

        # Wait for completion
        for _ in range(10):
            poll = client.get(f"/api/v1/transcription/jobs/{job_id}")
            if poll.json()["status"] in ("completed", "failed"):
                break
            time.sleep(0.1)

        del_resp = client.delete(f"/api/v1/transcription/jobs/{job_id}")
        assert del_resp.status_code == 204

        assert client.get(f"/api/v1/transcription/jobs/{job_id}").status_code == 404


class TestJobStore:
    def test_create_and_retrieve_job(self, job_store):
        job = job_store.create_job("test.wav", 1024)
        retrieved = job_store.get_job(job.job_id)
        assert retrieved is not None
        assert retrieved.status == JobStatus.PENDING

    def test_update_status_to_completed(self, job_store):
        from tests.conftest import MOCK_RESULT
        job = job_store.create_job("test.wav", 1024)
        job_store.update_status(job.job_id, JobStatus.COMPLETED, result=MOCK_RESULT)
        updated = job_store.get_job(job.job_id)
        assert updated.status == JobStatus.COMPLETED
        assert updated.result is not None

    def test_evict_expired_completed_jobs(self, job_store):
        import uuid as _uuid
        from datetime import datetime, timezone, timedelta
        from app.models.schemas import JobStatus

        job = job_store.create_job("old.wav", 512)
        job_store.update_status(job.job_id, JobStatus.COMPLETED)

        # Backdate the job
        with job_store._lock:
            job_store._jobs[job.job_id].updated_at = datetime.now(timezone.utc) - timedelta(seconds=7200)

        job_store._ttl = 3600
        evicted = job_store.evict_expired()
        assert evicted == 1
        assert job_store.get_job(job.job_id) is None
