"""Unit tests for AudioProcessor — no API calls required."""

from pathlib import Path

import pytest

from app.services.audio_processor import (
    AudioProcessor,
    AudioProcessingError,
    UnsupportedFormatError,
    FileTooLargeError,
)


class TestValidate:
    def test_accepts_wav(self, short_wav_file, test_settings):
        proc = AudioProcessor(test_settings)
        mime = proc.validate(short_wav_file)
        assert mime == "audio/wav"

    def test_accepts_mp3(self, tmp_path, test_settings):
        f = tmp_path / "audio.mp3"
        f.write_bytes(b"fake mp3 data")
        proc = AudioProcessor(test_settings)
        mime = proc.validate(f)
        assert mime == "audio/mpeg"

    def test_accepts_all_supported_formats(self, tmp_path, test_settings):
        proc = AudioProcessor(test_settings)
        for ext in test_settings.supported_formats:
            f = tmp_path / f"audio.{ext}"
            f.write_bytes(b"x")
            mime = proc.validate(f)
            assert isinstance(mime, str)
            assert "/" in mime

    def test_rejects_unsupported_format(self, tmp_path, test_settings):
        bad = tmp_path / "audio.xyz"
        bad.write_bytes(b"fake data")
        proc = AudioProcessor(test_settings)
        with pytest.raises(UnsupportedFormatError, match="xyz"):
            proc.validate(bad)

    def test_rejects_oversized_file(self, tmp_path, test_settings):
        test_settings.max_file_size_bytes = 10
        big = tmp_path / "big.wav"
        big.write_bytes(b"x" * 100)
        proc = AudioProcessor(test_settings)
        with pytest.raises(FileTooLargeError):
            proc.validate(big)

    def test_error_message_includes_limit_in_mb(self, tmp_path, test_settings):
        test_settings.max_file_size_bytes = 200 * 1024 * 1024
        big = tmp_path / "big.wav"
        big.write_bytes(b"x" * (201 * 1024 * 1024))
        proc = AudioProcessor(test_settings)
        with pytest.raises(FileTooLargeError, match="200 MB"):
            proc.validate(big)
