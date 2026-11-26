from abc import ABC, abstractmethod

from .schema import TTSRequest, TTSResponse

from abc import ABC, abstractmethod

from .schema import TTSRequest, TTSResponse


class TTS(ABC):
    @abstractmethod
    def synthesize(self, req: TTSRequest) -> TTSResponse:
        """One sentence in, complete audio for that sentence out."""