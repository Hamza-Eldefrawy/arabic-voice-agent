# interfaces/types.py
from typing import Literal
from pydantic import BaseModel, Field

class ConversationMessage(BaseModel):
    role: Literal["user", "assistant"]
    content: str

# ASR
class ASRRequest(BaseModel):
    audio: bytes
    audio_format: str = "wav"
    language: str | None = None

class ASRResponse(BaseModel):
    text: str
    language: str | None = None
    is_final: bool = True  

# Brain
class BrainRequest(BaseModel):
    user_message: str
    conversation_history: list[ConversationMessage] = Field(default_factory=list)

class BrainChunk(BaseModel):          # was BrainResponse: now one streamed piece
    text: str

# TTS
class TTSRequest(BaseModel):          # one sentence at a time
    text: str
    language: str = "ar"
    voice_id: str | None = None

class TTSResponse(BaseModel):
    audio: bytes
    audio_format: str = "wav"
    sample_rate: int                  # required