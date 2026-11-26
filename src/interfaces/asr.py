from abc import ABC, abstractmethod

from .schema import ASRRequest, ASRResponse


class ASR(ABC):
    @abstractmethod
    def listen(self) -> ASRResponse:
        """Owns mic, VAD, end-of-speech. Blocks until one utterance is done."""

    @abstractmethod
    def transcribe(self, req: ASRRequest) -> ASRResponse:
        """Bytes in, text out. Used internally by listen() and for eval/tests."""