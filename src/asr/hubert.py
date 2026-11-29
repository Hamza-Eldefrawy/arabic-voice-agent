"""HuBERT ASR (CTC).

Needs:  pip install transformers soundfile
        and a PyTorch build with CUDA if you want to run on the GPU.

The checkpoint must be a HuBERT model FINE-TUNED FOR CTC (HubertForCTC) with an
Arabic vocabulary. A plain pre-trained HuBERT has no output layer, and an English
checkpoint (for example facebook/hubert-large-ls960-ft) can only write English letters.
Set the checkpoint name in ASRConfig.hubert_model.
"""
import io

import numpy as np
import soundfile as sf
import torch
import torchaudio
from transformers import AutoProcessor, HubertForCTC

from src.asr.segmented import SegmentedASR
from src.asr.sources import SAMPLE_RATE, AudioSource
from src.config import ASRConfig
from src.interfaces.schema import ASRRequest, ASRResponse

MIN_SAMPLES = 1600  # 100 ms. Very short input can fail inside the model, so we pad with zeros.


class HubertASR(SegmentedASR):
    uses_context = False  # CTC models have no prompt

    def __init__(
        self,
        source: AudioSource,
        cfg: ASRConfig | None = None,
        device: str | None = None,
    ):
        super().__init__(source, cfg)
        if not self.cfg.hubert_model:
            raise ValueError("Set ASRConfig.hubert_model to a CTC fine-tuned HuBERT checkpoint")

        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.processor = AutoProcessor.from_pretrained(self.cfg.hubert_model)
        self.model = HubertForCTC.from_pretrained(self.cfg.hubert_model).to(self.device).eval()
        if self.device == "cuda":
            self.model.half()  # faster and uses less memory

    def transcribe(self, request: ASRRequest) -> ASRResponse:
        """Bytes (WAV) in, text out. For tests, benchmarks and WER, no mic needed."""
        audio = self._load_audio(request.audio)
        return ASRResponse(text=self._decode(audio), language=self.cfg.language)

    def _decode(self, audio: np.ndarray, prompt: str = "") -> str:
        if audio.shape[0] < MIN_SAMPLES:
            audio = np.pad(audio, (0, MIN_SAMPLES - audio.shape[0]))

        # the processor normalizes the audio the same way the model was trained
        inputs = self.processor(audio, sampling_rate=SAMPLE_RATE, return_tensors="pt")
        values = inputs.input_values.to(self.device, dtype=self.model.dtype)

        with self._model_lock, torch.inference_mode():
            logits = self.model(values).logits  # one forward pass, no step-by-step decoding

        ids = torch.argmax(logits, dim=-1).cpu()  # best token for every time step
        return self.processor.batch_decode(ids)[0].strip()  # CTC rule: merge repeats, remove blanks

    @staticmethod
    def _load_audio(data: bytes) -> np.ndarray:
        audio, rate = sf.read(io.BytesIO(data), dtype="float32", always_2d=True)
        audio = audio.mean(axis=1)  # stereo -> mono
        if rate != SAMPLE_RATE:
            audio = torchaudio.functional.resample(torch.from_numpy(audio), rate, SAMPLE_RATE).numpy()
        return audio