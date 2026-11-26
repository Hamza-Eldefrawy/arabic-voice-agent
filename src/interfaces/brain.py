from abc import ABC, abstractmethod
from collections.abc import Iterator

from .schema import BrainChunk, BrainRequest


class Brain(ABC):
    @abstractmethod
    def respond(self, req: BrainRequest) -> Iterator[BrainChunk]:
        """Stream text pieces. Tools are handled inside."""