"""OpenAI Audio Transcription API-based ASR.

Note: This implementation performs utterance-level transcription (not true
streaming ASR). It collects one complete utterance from AudioSource using
energy-based endpointing, wraps the PCM16 mono 16 kHz audio into an in-memory
WAV buffer, sends it to OpenAI's audio transcription endpoint, and emits a
single final ASRResponse(is_final=True).
"""
from collections import deque
import io
import logging
import os
import time
from typing import Iterator
import wave

import numpy as np
from openai import APIConnectionError, APIError, APITimeoutError, AuthenticationError, BadRequestError, OpenAI

from src.asr.sources import FRAME_BYTES, SAMPLE_RATE, AudioSource
from src.config import ASRConfig, settings
from src.interfaces.asr import ASR
from src.interfaces.schema import ASRRequest, ASRResponse

logger = logging.getLogger(__name__)

FRAME_MS = FRAME_BYTES // 2 * 1000 // SAMPLE_RATE  # 32 ms
RMS_SPEECH_THRESHOLD = 0.015


def pcm16_to_wav_bytes(pcm_bytes: bytes, sample_rate: int = SAMPLE_RATE, channels: int = 1) -> bytes:
    """Wrap raw PCM16 little-endian bytes into an in-memory WAV file."""
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(channels)
        wf.setsampwidth(2)  # 16-bit PCM
        wf.setframerate(sample_rate)
        wf.writeframes(pcm_bytes)
    return buf.getvalue()


class OpenAIASR(ASR):
    """Utterance-level ASR backed by OpenAI's Audio Transcription API."""

    def __init__(
        self,
        source: AudioSource,
        cfg: ASRConfig | None = None,
        api_key: str | None = None,
        base_url: str | None = None,
        timeout: float | None = None,
    ):
        self.source = source
        self.cfg = cfg or ASRConfig()
        resolved_key = api_key or os.getenv("OPENAI_API_KEY") or settings.openai_api_key
        resolved_base = base_url or os.getenv("OPENAI_API_BASE") or settings.openai_api_base
        self.timeout = timeout if timeout is not None else self.cfg.openai_timeout
        self.model = self.cfg.openai_model
        self.client = OpenAI(
            api_key=resolved_key,
            base_url=resolved_base,
            timeout=self.timeout,
            max_retries=1,
        )

    def transcribe(self, request: ASRRequest) -> ASRResponse:
        """Transcribe WAV bytes via OpenAI Audio Transcription API."""
        language = request.language or self.cfg.language
        if not request.audio:
            return ASRResponse(text="", language=language, is_final=True)

        wav_buf = io.BytesIO(request.audio)
        wav_buf.name = "audio.wav"
        text = self._call_api(wav_buf, language)
        return ASRResponse(text=text, language=language, is_final=True)

    def listen(self) -> ASRResponse:
        """Block until one utterance is done and return its final transcription."""
        final = ASRResponse(text="", language=self.cfg.language, is_final=True)
        for final in self.listen_stream():
            pass
        return final

    def listen_stream(self) -> Iterator[ASRResponse]:
        """Collect one utterance and yield a single final ASRResponse.

        This is utterance-level transcription, not true streaming ASR; no
        partial results are fabricated.
        """
        cfg = self.cfg
        min_run = cfg.min_speech_frames
        pre_roll: deque[bytes] = deque(maxlen=cfg.pre_roll_ms // FRAME_MS + min_run)

        t_start = time.perf_counter()
        speech_run = 0
        utterance: list[bytes] = []

        while True:
            frame = self.source.read()
            if frame is None:
                continue
            pre_roll.append(frame)
            if self._is_speech(frame):
                speech_run += 1
                if speech_run >= min_run:
                    utterance.extend(pre_roll)
                    break
            else:
                speech_run = 0

        silence_ms = 0
        utterance_ms = len(utterance) * FRAME_MS
        while True:
            frame = self.source.read()
            if frame is None:
                continue
            utterance.append(frame)
            utterance_ms += FRAME_MS
            if self._is_speech(frame):
                silence_ms = 0
            else:
                silence_ms += FRAME_MS
            if silence_ms >= cfg.silence_ms or utterance_ms >= cfg.max_utterance_s * 1000:
                break

        t_collected = time.perf_counter()
        pcm_bytes = b"".join(utterance)
        if not pcm_bytes:
            yield ASRResponse(text="", language=cfg.language, is_final=True)
            return

        wav_bytes = pcm16_to_wav_bytes(pcm_bytes, sample_rate=SAMPLE_RATE, channels=1)
        t_converted = time.perf_counter()

        wav_buf = io.BytesIO(wav_bytes)
        wav_buf.name = "audio.wav"
        text = self._call_api(wav_buf, cfg.language)
        t_done = time.perf_counter()

        logger.info(
            "[openai_asr] collect=%.0fms convert=%.1fms api=%.0fms total=%.0fms",
            (t_collected - t_start) * 1000,
            (t_converted - t_collected) * 1000,
            (t_done - t_converted) * 1000,
            (t_done - t_start) * 1000,
        )
        yield ASRResponse(text=text, language=cfg.language, is_final=True)

    def close(self) -> None:
        self.source.close()

    def _call_api(self, wav_buf: io.BytesIO, language: str) -> str:
        try:
            kwargs: dict = {"model": self.model, "file": wav_buf}
            if language:
                kwargs["language"] = language
            resp = self.client.audio.transcriptions.create(**kwargs)
            return (getattr(resp, "text", None) or "").strip()
        except AuthenticationError as e:
            logger.error("[openai_asr] authentication failed: %s", type(e).__name__)
            raise
        except APITimeoutError as e:
            logger.error("[openai_asr] request timed out: %s", type(e).__name__)
            raise
        except (BadRequestError, APIConnectionError, APIError) as e:
            logger.error("[openai_asr] API error: %s", type(e).__name__)
            raise

    @staticmethod
    def _is_speech(frame: bytes) -> bool:
        samples = np.frombuffer(frame, dtype=np.int16).astype(np.float32) / 32768.0
        rms = float(np.sqrt(np.mean(samples * samples)))
        return rms >= RMS_SPEECH_THRESHOLD
