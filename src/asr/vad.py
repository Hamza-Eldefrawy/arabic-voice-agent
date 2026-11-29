"""Voice activity detection, one 512-sample frame at a time.

Needs:  pip install silero-vad   (pulls torch; the CPU build is enough)
To use another VAD (e.g. webrtcvad), keep the same two methods: reset() and is_speech().
"""
import numpy as np
import torch
from silero_vad import load_silero_vad


class SileroVAD:
    def __init__(self, threshold: float = 0.5):
        self.model = load_silero_vad(onnx=True)
        self.threshold = threshold

    def reset(self) -> None:
        self.model.reset_states()

    def is_speech(self, frame: bytes) -> bool:
        audio = np.frombuffer(frame, dtype=np.int16).astype(np.float32) / 32768.0
        prob = self.model(torch.from_numpy(audio), 16000).item()
        return prob >= self.threshold