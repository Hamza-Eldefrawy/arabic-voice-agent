import io
import struct
import sys
import wave
from types import SimpleNamespace
from unittest.mock import MagicMock

import httpx
import pytest
from openai import APIError, APITimeoutError, AuthenticationError

from src.asr.factory import build_asr
from src.asr.openai_asr import OpenAIASR, pcm16_to_wav_bytes
from src.asr.sources import FRAME_SAMPLES, QueueSource, SAMPLE_RATE
from src.config import ASRConfig
from src.interfaces.schema import ASRRequest, ASRResponse


def _make_tone_frame(amplitude: int = 8000) -> bytes:
    """Create one 512-sample PCM16 mono frame above the RMS speech threshold."""
    return struct.pack(f"<{FRAME_SAMPLES}h", *([amplitude, -amplitude] * (FRAME_SAMPLES // 2)))


def _make_silence_frame() -> bytes:
    return b"\x00" * (FRAME_SAMPLES * 2)


def test_pcm16_to_wav_bytes_format():
    pcm = _make_tone_frame()
    wav_bytes = pcm16_to_wav_bytes(pcm, sample_rate=16000, channels=1)

    with wave.open(io.BytesIO(wav_bytes), "rb") as wf:
        assert wf.getnchannels() == 1
        assert wf.getsampwidth() == 2
        assert wf.getframerate() == 16000
        assert wf.readframes(wf.getnframes()) == pcm


def test_transcribe_success_mocked():
    asr = OpenAIASR(QueueSource(), ASRConfig(engine="openai", language="ar"), api_key="test-key")
    asr.client = MagicMock()
    asr.client.audio.transcriptions.create.return_value = SimpleNamespace(text="  أهلاً بك  ")

    wav_bytes = pcm16_to_wav_bytes(_make_tone_frame())
    resp = asr.transcribe(ASRRequest(audio=wav_bytes, language="ar"))

    assert isinstance(resp, ASRResponse)
    assert resp.text == "أهلاً بك"
    assert resp.language == "ar"
    assert resp.is_final is True
    asr.client.audio.transcriptions.create.assert_called_once()


def test_transcribe_empty_audio_skips_api():
    asr = OpenAIASR(QueueSource(), ASRConfig(engine="openai"), api_key="test-key")
    asr.client = MagicMock()

    resp = asr.transcribe(ASRRequest(audio=b"", language="ar"))
    assert resp.text == ""
    assert resp.is_final is True
    asr.client.audio.transcriptions.create.assert_not_called()


def test_transcribe_authentication_error():
    asr = OpenAIASR(QueueSource(), ASRConfig(engine="openai"), api_key="bad-key")
    asr.client = MagicMock()
    req = httpx.Request("POST", "https://api.openai.com/v1/audio/transcriptions")
    resp = httpx.Response(401, request=req)
    asr.client.audio.transcriptions.create.side_effect = AuthenticationError(
        "Invalid API key", response=resp, body=None
    )

    with pytest.raises(AuthenticationError):
        asr.transcribe(ASRRequest(audio=pcm16_to_wav_bytes(_make_tone_frame()), language="ar"))


def test_transcribe_timeout_and_service_errors():
    asr = OpenAIASR(QueueSource(), ASRConfig(engine="openai"), api_key="test-key")
    asr.client = MagicMock()
    req = httpx.Request("POST", "https://api.openai.com/v1/audio/transcriptions")

    asr.client.audio.transcriptions.create.side_effect = APITimeoutError(request=req)
    with pytest.raises(APITimeoutError):
        asr.transcribe(ASRRequest(audio=pcm16_to_wav_bytes(_make_tone_frame()), language="ar"))

    asr.client.audio.transcriptions.create.side_effect = APIError("Server error", request=req, body=None)
    with pytest.raises(APIError):
        asr.transcribe(ASRRequest(audio=pcm16_to_wav_bytes(_make_tone_frame()), language="ar"))


def test_factory_selects_openai_without_importing_faster_whisper():
    sys.modules.pop("faster_whisper", None)
    sys.modules.pop("src.asr.whisper", None)

    cfg = ASRConfig(engine="openai", openai_model="gpt-4o-mini-transcribe")
    asr = build_asr(QueueSource(), cfg)

    assert isinstance(asr, OpenAIASR)
    assert asr.model == "gpt-4o-mini-transcribe"
    assert "faster_whisper" not in sys.modules


def test_listen_stream_session_controller_compatibility():
    source = QueueSource()
    cfg = ASRConfig(engine="openai", min_speech_frames=2, silence_ms=64, pre_roll_ms=32)
    asr = OpenAIASR(source, cfg, api_key="test-key")
    asr.client = MagicMock()
    asr.client.audio.transcriptions.create.return_value = SimpleNamespace(text="عايز احجز موعد")

    # Push 3 speech frames followed by 3 silence frames (> 64ms)
    for _ in range(3):
        source.push(_make_tone_frame())
    for _ in range(3):
        source.push(_make_silence_frame())

    responses = list(asr.listen_stream())
    assert len(responses) == 1
    assert responses[0].text == "عايز احجز موعد"
    assert responses[0].is_final is True
    assert responses[0].language == "ar"

    # Verify the uploaded file was a valid 16 kHz mono WAV
    call_kwargs = asr.client.audio.transcriptions.create.call_args.kwargs
    uploaded = call_kwargs["file"]
    uploaded.seek(0)
    with wave.open(uploaded, "rb") as wf:
        assert wf.getnchannels() == 1
        assert wf.getframerate() == SAMPLE_RATE
        assert wf.getsampwidth() == 2
