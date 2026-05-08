# Transcription Service

A production-grade speech-to-text pipeline built on [faster-whisper](https://github.com/SYSTRAN/faster-whisper), exposed as a FastAPI service with async job support.

---

## Architecture

```
┌─────────────────────────────────────────────────────────────┐
│                        FastAPI App                          │
│                                                             │
│  POST /api/v1/transcription/sync   ─► sync (short files)   │
│  POST /api/v1/transcription/async  ─► job queue (any size) │
│  GET  /api/v1/transcription/jobs/{id}  ─► poll result      │
│  GET  /health                                               │
└────────────────────┬────────────────────────────────────────┘
                     │
          ┌──────────▼──────────┐
          │   AudioProcessor    │
          │  • Extension check  │
          │  • File size limit  │
          │  • MIME resolution  │
          └──────────┬──────────┘
                     │  raw bytes + mime type
          ┌──────────▼──────────┐
          │  TranscriptionSvc   │
          │  Deepgram REST API  │
          │  • utterances       │
          │  • word timestamps  │
          │  • lang detection   │
          └──────────┬──────────┘
                     │
          ┌──────────▼──────────┐
          │  TranscriptionResult│
          │  segments + words   │
          │  absolute timestamps│
          └─────────────────────┘
```

---

## Engineering Decisions

### Why Deepgram?

[Deepgram](https://deepgram.com) is a production-grade managed STT API:

| Property | Self-hosted Whisper | Deepgram nova-2 |
|---|---|---|
| Infrastructure | You manage GPU/CPU | Managed, auto-scaled |
| Cold start | Model load (~5–30s) | None |
| Word timestamps | Needs extra tooling | Built-in |
| Diarization | Needs post-processing | Built-in flag |
| Long audio | Requires chunking logic | Handled server-side |
| Languages | 99 | 30+ (nova-2) |

The `DeepgramClient` is instantiated once at startup and reused — the underlying
`httpx` connection pool stays warm across requests.

### How different audio formats are handled

The file extension is validated against an allow-list and mapped to a MIME type.
The **original bytes are forwarded directly** to Deepgram without any local
re-encoding — Deepgram's ingest layer decodes WAV, MP3, MP4, M4A, OGG, FLAC,
WEBM, AAC, OPUS, and WMA natively.

Adding a new format: append to `Settings.supported_formats` and add an entry
to `_MIME_MAP` in [audio_processor.py](app/services/audio_processor.py).

### How long audio is handled

Deepgram processes audio of any length server-side — there is no client-side
chunking requirement. The service:

1. Validates size ≤ `MAX_FILE_SIZE_BYTES` (500 MB default; Deepgram supports up to 2 GB)
2. Sends the full file in one API call
3. Receives utterances with absolute timestamps directly

**Long file async flow:**
- Files > `SYNC_DURATION_LIMIT_MS` (5 min) should use `POST /async`
- Returns a `job_id` immediately (HTTP 202)
- Background thread calls the Deepgram API and updates `JobStore`
- Client polls `GET /jobs/{id}` — response includes `progress_percent`

---

## Project Layout

```
transcription/
├── app/
│   ├── main.py                     # FastAPI app, lifespan, middleware
│   ├── api/routes/
│   │   ├── transcription.py        # /sync, /async, /jobs endpoints
│   │   └── health.py
│   ├── core/
│   │   ├── config.py               # Pydantic Settings (env-driven)
│   │   └── logging_config.py       # structlog, JSON in prod
│   ├── models/
│   │   └── schemas.py              # Pydantic request/response models
│   ├── services/
│   │   ├── audio_processor.py      # Format handling + chunking
│   │   └── transcription_service.py# Whisper wrapper
│   └── workers/
│       └── job_store.py            # In-process job tracking (swap for Redis)
├── tests/
│   ├── conftest.py                 # Fixtures, synthetic audio, DI overrides
│   ├── test_audio_processor.py
│   └── test_transcription_api.py
├── scripts/
│   └── transcribe.py               # CLI for quick local use
├── Dockerfile
├── docker-compose.yml
├── requirements.txt
└── pyproject.toml
```

---

## Getting Started

### Local (venv)

```bash
# System requirement: ffmpeg
sudo apt-get install ffmpeg        # Debian/Ubuntu
brew install ffmpeg                # macOS

python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# Start the service
uvicorn app.main:app --reload

# Swagger UI → http://localhost:8000/docs
```

### Docker

```bash
docker compose up --build
```

---

## Usage

### Sync — short files (≤5 min)

```bash
curl -X POST http://localhost:8000/api/v1/transcription/sync \
  -F "file=@audio.mp3" \
  -F "language=en" \
  -F "word_timestamps=false"
```

Response:
```json
{
  "language": "en",
  "language_probability": 0.99,
  "duration": 12.4,
  "segments": [
    { "id": 0, "start": 0.0, "end": 3.2, "text": "Hello, this is a test." },
    { "id": 1, "start": 3.2, "end": 6.8, "text": "The pipeline handles timestamps." }
  ],
  "full_text": "Hello, this is a test. The pipeline handles timestamps.",
  "processing_time_seconds": 1.23
}
```

### Async — long files

```bash
# Submit
curl -X POST http://localhost:8000/api/v1/transcription/async \
  -F "file=@long_recording.mp3" \
  -F "language=en"
# → {"job_id": "abc-123", "status": "pending", ...}

# Poll
curl http://localhost:8000/api/v1/transcription/jobs/abc-123
# → {"status": "completed", "progress_percent": 100, "result": {...}}
```

### CLI

```bash
python scripts/transcribe.py audio.mp3
python scripts/transcribe.py audio.wav --model large-v3 --words --output result.json
```

---

## Configuration

All settings are environment variables (see `.env.example`).

| Variable | Default | Description |
|---|---|---|
| `DEEPGRAM_API_KEY` | _(required)_ | Your Deepgram API key |
| `DEEPGRAM_MODEL` | `nova-2` | Model: `nova-2`, `nova`, `enhanced`, `base` |
| `DEEPGRAM_LANGUAGE` | _(auto)_ | Force language (ISO 639-1), e.g. `en` |
| `DEEPGRAM_DETECT_LANGUAGE` | `true` | Auto-detect language when no language set |
| `DEEPGRAM_SMART_FORMAT` | `true` | Auto-punctuation, numerals, dates |
| `DEEPGRAM_DIARIZE` | `false` | Speaker diarization |
| `DEEPGRAM_SUMMARIZE` | `false` | Include AI summary |
| `SYNC_DURATION_LIMIT_MS` | `300000` | Threshold for recommending async (5 min) |
| `MAX_FILE_SIZE_BYTES` | `524288000` | 500 MB |

---

## Running Tests

```bash
pip install -r requirements-dev.txt
pytest --cov=app --cov-report=term-missing
```

Tests use synthetically generated WAV files (pure sine wave via `wave` stdlib) — no real audio files or model downloads required.

---

## Production Design Decisions

### Concurrent Uploads

FastAPI's async event loop handles multiple in-flight requests natively. Blocking work (Deepgram API call) is offloaded to a thread pool via `run_in_executor`. `JobStore` uses a `threading.Lock` for safe concurrent writes.

For higher scale: multiple uvicorn workers + Celery + Redis job queue. Rate limiting via `slowapi` (e.g. 10 uploads/min per API key). Backpressure: return `429` when queue depth exceeds a threshold.

### Storage

| Layer | Development | Production |
|---|---|---|
| Audio files | `/tmp` (deleted after transcription) | S3/GCS with pre-signed upload URLs; lifecycle policy to auto-delete after N days |
| Transcription results | In-process dict (1hr TTL) | PostgreSQL — `segments` stored as JSONB for full-text search |
| Job state | In-process dict | Redis — shared across workers, automatic TTL expiry |

### Retry & Recovery

Implemented in [`app/api/routes/transcription.py`](app/api/routes/transcription.py) — exponential backoff, 3 attempts:

```
Attempt 1 → wait 2s → Attempt 2 → wait 4s → Attempt 3 → FAILED
```

Only transient errors are retried (network, 5xx). Client errors (`UnsupportedFormatError`, `FileTooLargeError`) fail immediately. Failed jobs retain their `job_id` for manual re-inspection or re-trigger without re-uploading.

### API Design

- **Versioned URLs** (`/api/v1/`) — breaking changes ship as `/v2/`
- **Sync/async split** — sync for ≤5 min (simple); async with polling for longer files (avoids timeouts)
- **OpenAPI auto-generated** — `/docs`, `/redoc`, `/openapi.json` for SDK generation
- **Structured errors** — consistent `{"detail": "..."}` shape on all 4xx/5xx

Production additions: `Authorization: Bearer` API key auth, `X-Request-ID` tracing header, webhook callbacks (POST result to `callback_url` instead of polling).

### Summary Table

| Concern | Current | Production upgrade |
|---|---|---|
| Concurrency | Async event loop + thread pool | Multiple uvicorn workers + Celery |
| Job queue | `BackgroundTasks` in-process | Celery + Redis |
| Audio storage | `/tmp` (ephemeral) | S3 / GCS with presigned URLs |
| Transcript storage | In-process dict | PostgreSQL (JSONB segments) |
| Auth | None | API key / JWT middleware |
| Rate limiting | None | `slowapi` or API gateway |
| Retries | Exponential backoff × 3 | Celery `autoretry_for` + dead-letter queue |
| Observability | structlog JSON | OpenTelemetry → Datadog/Grafana |
