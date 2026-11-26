from pydantic import BaseModel
from pydantic_settings import BaseSettings, SettingsConfigDict

class ASRConfig(BaseModel):
    model: str = "large-v3"
    language: str = "ar"
    silence_ms: int = 600          # end-of-speech wait
    max_utterance_s: int = 15

class BrainConfig(BaseModel):
    model: str = "gpt-4o-mini"
    max_history: int = 10          # messages kept
    system_prompt_path: str = "prompts/system_ar.txt"

class TTSConfig(BaseModel):
    engine: str = "azure"
    voice_id: str = "female"
    language: str = "ar"

class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env", env_nested_delimiter="__"
    )
    asr: ASRConfig = ASRConfig()
    brain: BrainConfig = BrainConfig()
    tts: TTSConfig = TTSConfig()

    # secrets, read from .env
    llm_api_key: str = ""
    tts_api_key: str = ""

settings = Settings()