import io
import os
import site
import sys
from pathlib import Path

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

from src.asr.segmented import SegmentedASR
from src.asr.sources import AudioSource
from src.config import ASRConfig
from src.interfaces.schema import ASRRequest, ASRResponse


class FasterWhisperASR(SegmentedASR):
    uses_context = True  # Whisper can take the previous text as initial_prompt

    def __init__(
        self,
        source: AudioSource,
        model_size: str | None = None,
        cfg: ASRConfig | None = None,
        device: str = "cuda",
        compute_type: str = "int8_float16",  # int8_float16, float16
    ):
        super().__init__(source, cfg)
        model = model_size or self.cfg.model_size
        self.model = WhisperModel(model, device=device, compute_type=compute_type)

    def transcribe(self, request: ASRRequest) -> ASRResponse:
        """Bytes (WAV) in, text out. For tests, benchmarks and WER, no mic needed."""
        with self._model_lock:
            segments, info = self.model.transcribe(
                io.BytesIO(request.audio),
                language=request.language or self.cfg.language,
            )
            text = " ".join(segment.text for segment in segments)

        return ASRResponse(text=text.strip(), language=info.language)

    def _decode(self, audio: np.ndarray, prompt: str = "") -> str:
        with self._model_lock:
            segments, _ = self.model.transcribe(
                audio,
                language=self.cfg.language,
                beam_size=self.cfg.beam_size,
                initial_prompt=prompt or None,
                condition_on_previous_text=False,
                vad_filter=False,  # our own VAD already cut the audio
            )
            # the generator must be consumed inside the lock
            return " ".join(s.text.strip() for s in segments if s.no_speech_prob < 0.8).strip()
