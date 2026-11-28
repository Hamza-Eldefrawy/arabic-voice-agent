import io
import os
import site
import sys
from pathlib import Path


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

from src.interfaces.asr import ASR
from src.interfaces.schema import ASRRequest, ASRResponse


class FasterWhisperASR(ASR):

    def __init__(self, model_size="small"):
        self.model_size = model_size
        self.model = WhisperModel(
            model_size,
            device="cuda",
            compute_type="int8_float16", # int8_float16, float16
        )

    def listen(self) -> ASRResponse:
        raise NotImplementedError("listen() is not implemented for FasterWhisperASR yet.")

    def transcribe(self, request: ASRRequest) -> ASRResponse:
        segments, info = self.model.transcribe(
            io.BytesIO(request.audio),
            language=request.language,
        )

        text = " ".join(segment.text for segment in segments)

        return ASRResponse(
            text=text.strip(),
            language=info.language,
        )