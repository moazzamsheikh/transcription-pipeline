from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    # App
    app_name: str = "Transcription Service"
    app_version: str = "1.0.0"
    environment: Literal["development", "staging", "production"] = "development"
    debug: bool = False

    # Deepgram
    deepgram_api_key: str = ""
    # Recommended models: nova-2 (best accuracy), nova, base, enhanced
    deepgram_model: str = "nova-2"
    deepgram_language: str | None = None          # None = auto-detect
    deepgram_detect_language: bool = True
    deepgram_smart_format: bool = True            # auto-punctuation, numerals, etc.
    deepgram_diarize: bool = False                # speaker diarization
    deepgram_profanity_filter: bool = False
    deepgram_redact: list[str] = []               # e.g. ["pci", "ssn"]
    deepgram_summarize: bool = False
    deepgram_topics: bool = False
    deepgram_intents: bool = False
    deepgram_sentiment: bool = False

    # Audio processing
    # Deepgram accepts all formats natively — validation only
    supported_formats: list[str] = ["wav", "mp3", "mp4", "m4a", "ogg", "flac", "webm", "aac", "opus", "wma"]

    # File limits
    # Deepgram supports up to 2 GB — we enforce a lower operational limit
    max_file_size_bytes: int = 500 * 1024 * 1024   # 500 MB
    sync_duration_limit_ms: int = 5 * 60 * 1000    # files > 5 min recommended async

    # Storage
    upload_dir: Path = Path("/tmp/transcription/uploads")

    # Jobs
    job_ttl_seconds: int = 3600   # completed jobs kept for 1 hour

    model_config = {"env_file": ".env", "env_file_encoding": "utf-8"}


@lru_cache
def get_settings() -> Settings:
    return Settings()
