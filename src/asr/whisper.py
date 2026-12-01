from collections import deque
import io
import os
import site
import sys
import threading
from pathlib import Path
from typing import Iterator

import numpy as np


def _register_cuda_dlls() -> None:
    """Expose pip-installed NVIDIA CUDA/cuDNN DLLs to Windows DLL search."""
    if sys.platform != "win32":
        return
    for sp in site.getsitepackages():
        nvidia_dir = Path(sp) / "nvidia"
        if not nvidia_dir.is_dir():
            continue
        for bin_dir in nvidia_dir.glob("*/bin"):
            if bin_dir.is_dir():
                bin_str = str(bin_dir)
                os.add_dll_directory(bin_str)
                if bin_str not in os.environ.get("PATH", ""):
                    os.environ["PATH"] = bin_str + os.pathsep + os.environ.get("PATH", "")


_register_cuda_dlls()

from faster_whisper import WhisperModel

from src.asr.sources import FRAME_BYTES, SAMPLE_RATE, AudioSource
from src.config import ASRConfig
from src.interfaces.asr import ASR
from src.interfaces.schema import ASRRequest, ASRResponse

FRAME_MS = FRAME_BYTES // 2 * 1000 // SAMPLE_RATE  # 32 ms
RMS_SPEECH_THRESHOLD = 0.015


class FasterWhisperASR(ASR):
    def __init__(
        self,
        source: AudioSource,
        cfg: ASRConfig | None = None,
        device: str = "cpu",
        compute_type: str = "int8",  # int8_float16, float16 -> GPU, int8 -> CPU
    ):
        self.source = source
        self.cfg = cfg or ASRConfig()
        self._model_lock = threading.Lock()
        self.model = WhisperModel(self.cfg.model, device=device, compute_type=compute_type)

    def transcribe(self, request: ASRRequest) -> ASRResponse:
        """Bytes (WAV) in, text out. For tests, benchmarks and WER, no mic needed."""
        with self._model_lock:
            segments, info = self.model.transcribe(
                io.BytesIO(request.audio),
                language=request.language or self.cfg.language,
            )
            text = " ".join(segment.text for segment in segments)

        return ASRResponse(text=text.strip(), language=info.language)

    def listen(self) -> ASRResponse:
        """Block until one utterance is done and return its full text."""
        final = ASRResponse(text="", language=self.cfg.language)
        for final in self.listen_stream():
            pass
        return final

    def listen_stream(self) -> Iterator[ASRResponse]:
        """Collect one utterance using energy-based endpointing, then transcribe with Whisper."""
        cfg = self.cfg
        min_run = cfg.min_speech_frames
        pre_roll: deque[bytes] = deque(maxlen=cfg.pre_roll_ms // FRAME_MS + min_run)

        speech_run = 0
        utterance: list[bytes] = []

        # Wait for speech to start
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

        # Collect frames until trailing silence or max utterance length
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

        audio = np.frombuffer(b"".join(utterance), dtype=np.int16).astype(np.float32) / 32768.0
        text = self._decode(audio)
        yield ASRResponse(text=text, language=cfg.language, is_final=True)

    def close(self) -> None:
        self.source.close()

    def _decode(self, audio: np.ndarray) -> str:
        with self._model_lock:
            segments, _ = self.model.transcribe(
                audio,
                language=self.cfg.language,
                beam_size=self.cfg.beam_size,
                condition_on_previous_text=False,
                vad_filter=True,
            )
            return " ".join(s.text.strip() for s in segments if s.no_speech_prob < 0.8).strip()

    @staticmethod
    def _is_speech(frame: bytes) -> bool:
        samples = np.frombuffer(frame, dtype=np.int16).astype(np.float32) / 32768.0
        rms = float(np.sqrt(np.mean(samples * samples)))
        return rms >= RMS_SPEECH_THRESHOLD
