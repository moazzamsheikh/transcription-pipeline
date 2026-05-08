#!/usr/bin/env python3
"""
CLI for quick local transcription via the Deepgram API.

Usage:
    python scripts/transcribe.py audio.mp3
    python scripts/transcribe.py audio.wav --model nova-2 --language en --words
    python scripts/transcribe.py audio.flac --output result.json

The DEEPGRAM_API_KEY environment variable (or .env file) must be set.
"""

import argparse
import json
import sys
import time
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(
        description="Transcribe an audio file using the Deepgram API",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("audio_file", type=Path, help="Path to audio file")
    parser.add_argument("--model", default="nova-2", help="Deepgram model (default: nova-2)")
    parser.add_argument("--language", default=None, help="ISO 639-1 language code (default: auto-detect)")
    parser.add_argument("--words", action="store_true", help="Include word-level timestamps")
    parser.add_argument("--output", type=Path, default=None, help="Save JSON result to file")
    args = parser.parse_args()

    if not args.audio_file.exists():
        print(f"ERROR: File not found: {args.audio_file}", file=sys.stderr)
        sys.exit(1)

    from app.core.config import Settings
    from app.core.logging_config import configure_logging
    from app.services.transcription_service import TranscriptionService

    configure_logging(environment="development", debug=False)

    settings = Settings(deepgram_model=args.model)
    if not settings.deepgram_api_key:
        print("ERROR: DEEPGRAM_API_KEY is not set. Add it to .env or export it.", file=sys.stderr)
        sys.exit(1)

    service = TranscriptionService(settings)
    service.initialize()

    print(f"Transcribing: {args.audio_file}  (model: {args.model})", flush=True)
    t0 = time.perf_counter()

    result = service.transcribe(
        args.audio_file,
        language=args.language,
        word_timestamps=args.words,
    )

    elapsed = time.perf_counter() - t0

    print(f"\n{'='*60}")
    if result.language:
        print(f"Language   : {result.language}")
    print(f"Duration   : {result.duration:.1f}s")
    print(f"Processed  : {elapsed:.2f}s")
    print(f"Segments   : {len(result.segments)}")
    print(f"{'='*60}\n")

    for seg in result.segments:
        ts = f"[{_fmt(seg.start)} --> {_fmt(seg.end)}]"
        conf = f"  ({seg.confidence:.0%})" if seg.confidence else ""
        print(f"{ts}{conf}  {seg.text}")
        if args.words and seg.words:
            for w in seg.words:
                print(f"          {_fmt(w.start)}-{_fmt(w.end)}  {w.word!r}")

    print(f"\nFull text:\n{result.full_text}")

    if args.output:
        args.output.write_text(
            json.dumps(result.model_dump(), indent=2, ensure_ascii=False)
        )
        print(f"\nResult saved to: {args.output}")


def _fmt(seconds: float) -> str:
    m, s = divmod(int(seconds), 60)
    h, m = divmod(m, 60)
    return f"{h:02d}:{m:02d}:{s:02d}.{int((seconds % 1) * 1000):03d}"


if __name__ == "__main__":
    main()
