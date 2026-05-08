from datetime import datetime
from enum import Enum
from uuid import UUID

from pydantic import BaseModel, Field, field_validator


class JobStatus(str, Enum):
    PENDING = "pending"
    PROCESSING = "processing"
    COMPLETED = "completed"
    FAILED = "failed"


class TranscriptionSegment(BaseModel):
    id: int
    start: float = Field(..., description="Segment start time in seconds")
    end: float = Field(..., description="Segment end time in seconds")
    text: str
    confidence: float | None = Field(None, ge=0.0, le=1.0)
    words: list["WordTimestamp"] | None = None


class WordTimestamp(BaseModel):
    word: str
    start: float
    end: float
    probability: float | None = None


class TranscriptionResult(BaseModel):
    language: str | None = None
    language_probability: float | None = None
    duration: float = Field(..., description="Total audio duration in seconds")
    segments: list[TranscriptionSegment]
    full_text: str
    processing_time_seconds: float


class TranscriptionRequest(BaseModel):
    language: str | None = Field(None, description="ISO 639-1 code, e.g. 'en'. None = auto-detect")
    word_timestamps: bool = Field(False, description="Include per-word timestamps")
    model: str | None = Field(None, description="Override default Whisper model")


class JobResponse(BaseModel):
    job_id: UUID
    status: JobStatus
    created_at: datetime
    updated_at: datetime
    file_name: str
    file_size_bytes: int
    duration_hint_seconds: float | None = None
    result: TranscriptionResult | None = None
    error: str | None = None
    progress_percent: float | None = Field(None, ge=0.0, le=100.0)


class HealthResponse(BaseModel):
    status: str
    version: str
    model_loaded: bool
    device: str


TranscriptionSegment.model_rebuild()
