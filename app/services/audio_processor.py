"""
Audio pre-processing layer.

Responsibilities:
  - Extension allow-listing
  - File size enforcement
  - MIME type inference for Deepgram's Content-Type header

Deepgram accepts all common formats (WAV, MP3, MP4, M4A, OGG, FLAC, WEBM,
AAC, OPUS, WMA) directly — no ffmpeg conversion or resampling needed.
The original bytes are forwarded as-is.
"""

from pathlib import Path

import structlog

from app.core.config import Settings

log = structlog.get_logger(__name__)

_MIME_MAP: dict[str, str] = {
    "wav":  "audio/wav",
    "mp3":  "audio/mpeg",
    "mp4":  "audio/mp4",
    "m4a":  "audio/mp4",
    "ogg":  "audio/ogg",
    "flac": "audio/flac",
    "webm": "audio/webm",
    "aac":  "audio/aac",
    "opus": "audio/ogg",
    "wma":  "audio/x-ms-wma",
}


class AudioProcessingError(Exception):
    pass


class UnsupportedFormatError(AudioProcessingError):
    pass


class FileTooLargeError(AudioProcessingError):
    pass


class AudioProcessor:
    def __init__(self, settings: Settings) -> None:
        self._settings = settings

    def validate(self, file_path: Path) -> str:
        """
        Validate extension and file size.
        Returns the MIME type string to pass to Deepgram.
        """
        suffix = file_path.suffix.lstrip(".").lower()

        if suffix not in self._settings.supported_formats:
            raise UnsupportedFormatError(
                f"Format '{suffix}' is not supported. "
                f"Supported: {', '.join(self._settings.supported_formats)}"
            )

        size = file_path.stat().st_size
        if size > self._settings.max_file_size_bytes:
            mb = self._settings.max_file_size_bytes // (1024 * 1024)
            raise FileTooLargeError(f"File size {size} bytes exceeds the {mb} MB limit")

        mime = _MIME_MAP.get(suffix, "audio/mpeg")
        log.info("audio_validated", path=str(file_path), format=suffix, size_bytes=size, mime=mime)
        return mime
