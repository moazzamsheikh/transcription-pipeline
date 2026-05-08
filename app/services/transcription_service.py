"""
Transcription service backed by the Deepgram API.

Design notes:
  - Uses Deepgram's pre-recorded (REST) endpoint for file transcription.
  - The DeepgramClient is instantiated once at startup and reused (keeps the
    underlying httpx connection pool alive across requests).
  - Utterances are mapped to TranscriptionSegments so the API contract is
    identical to the previous Whisper implementation.
  - Word-level timestamps are always fetched from Deepgram and surfaced when
    the caller sets word_timestamps=True.
  - Language detection is automatic unless the caller specifies a language.
"""

import time
from pathlib import Path

import structlog

from app.core.config import Settings
from app.models.schemas import TranscriptionResult, TranscriptionSegment, WordTimestamp
from app.services.audio_processor import AudioProcessor

log = structlog.get_logger(__name__)


class TranscriptionError(Exception):
    pass


class TranscriptionService:
    def __init__(self, settings: Settings) -> None:
        self._settings = settings
        self._audio_processor = AudioProcessor(settings)
        self._client = None

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    def initialize(self) -> None:
        """Build the Deepgram client. Called once at startup."""
        from deepgram import DeepgramClient

        if not self._settings.deepgram_api_key:
            raise RuntimeError(
                "DEEPGRAM_API_KEY is not set. "
                "Add it to your .env file or environment variables."
            )

        self._client = DeepgramClient(api_key=self._settings.deepgram_api_key)
        log.info("deepgram_client_initialized", model=self._settings.deepgram_model)

    # Keep load_model as an alias so existing callers (lifespan, tests) work
    def load_model(self) -> None:
        self.initialize()

    @property
    def is_ready(self) -> bool:
        return self._client is not None

    @property
    def device(self) -> str:
        return "deepgram-api"

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def transcribe(
        self,
        file_path: Path,
        language: str | None = None,
        word_timestamps: bool = False,
        model_override: str | None = None,
        progress_callback=None,
    ) -> TranscriptionResult:
        """
        Transcribe an audio file via the Deepgram REST API.

        Returns a TranscriptionResult with per-utterance segments and
        optional word-level timestamps — same contract as before.
        """
        if not self.is_ready:
            self.initialize()

        from deepgram import PrerecordedOptions

        start_time = time.perf_counter()

        # Validate + get MIME type
        mime_type = self._audio_processor.validate(file_path)

        # Treat empty strings (e.g. Swagger UI defaults) as None
        model = (model_override or "").strip() or self._settings.deepgram_model
        lang = (language or "").strip() or self._settings.deepgram_language or None

        options = PrerecordedOptions(
            model=model,
            language=lang,
            detect_language=self._settings.deepgram_detect_language if not lang else False,
            smart_format=self._settings.deepgram_smart_format,
            punctuate=True,
            utterances=True,        # required for segment-level output
            utt_split=0.8,          # silence gap (seconds) that ends an utterance
            diarize=self._settings.deepgram_diarize,
            profanity_filter=self._settings.deepgram_profanity_filter,
            redact=self._settings.deepgram_redact or None,
            summarize=self._settings.deepgram_summarize,
            topics=self._settings.deepgram_topics,
            intents=self._settings.deepgram_intents,
            sentiment=self._settings.deepgram_sentiment,
        )

        log.info(
            "transcription_start",
            file=str(file_path),
            model=model,
            language=lang or "auto-detect",
        )

        if progress_callback:
            progress_callback(10.0)

        audio_bytes = file_path.read_bytes()
        payload = {"buffer": audio_bytes, "mimetype": mime_type}

        try:
            response = self._client.listen.rest.v("1").transcribe_file(payload, options)
        except Exception as exc:
            log.error("deepgram_api_error", error=str(exc))
            raise TranscriptionError(f"Deepgram API call failed: {exc}") from exc

        if progress_callback:
            progress_callback(90.0)

        result = self._parse_response(response, word_timestamps=word_timestamps)
        result.processing_time_seconds = round(time.perf_counter() - start_time, 3)

        log.info(
            "transcription_complete",
            segments=len(result.segments),
            language=result.language,
            duration_s=result.duration,
            processing_time_s=result.processing_time_seconds,
        )

        if progress_callback:
            progress_callback(100.0)

        return result

    # ------------------------------------------------------------------
    # Internal
    # ------------------------------------------------------------------

    def _parse_response(self, response, word_timestamps: bool) -> TranscriptionResult:
        metadata = response.metadata
        results = response.results

        duration = float(getattr(metadata, "duration", 0.0) or 0.0)

        # Language detection
        detected_language: str | None = None
        detected_language_prob: float | None = None
        channels = getattr(results, "channels", None) or []
        if channels:
            detected_language = getattr(channels[0], "detected_language", None)

        # Full transcript from the primary channel / first alternative
        full_text = ""
        if channels and getattr(channels[0], "alternatives", None):
            full_text = (channels[0].alternatives[0].transcript or "").strip()

        # Segments from utterances (natural sentence boundaries)
        utterances = getattr(results, "utterances", None) or []
        segments: list[TranscriptionSegment] = []

        for idx, utt in enumerate(utterances):
            words = None
            if word_timestamps and getattr(utt, "words", None):
                words = [
                    WordTimestamp(
                        word=w.punctuated_word or w.word,
                        start=round(float(w.start), 3),
                        end=round(float(w.end), 3),
                        probability=round(float(w.confidence), 4) if w.confidence is not None else None,
                    )
                    for w in utt.words
                ]

            segments.append(TranscriptionSegment(
                id=idx,
                start=round(float(utt.start), 3),
                end=round(float(utt.end), 3),
                text=(utt.transcript or "").strip(),
                confidence=round(float(utt.confidence), 4) if utt.confidence is not None else None,
                words=words,
            ))

        # Fall back: if no utterances (very short audio), build one segment
        # from the full-channel transcript
        if not segments and full_text:
            segments = [
                TranscriptionSegment(
                    id=0,
                    start=0.0,
                    end=duration,
                    text=full_text,
                )
            ]

        return TranscriptionResult(
            language=detected_language,
            language_probability=detected_language_prob,
            duration=round(duration, 3),
            segments=segments,
            full_text=full_text,
            processing_time_seconds=0.0,  # filled in by caller
        )
