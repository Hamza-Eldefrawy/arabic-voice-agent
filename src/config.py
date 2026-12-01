from pydantic import BaseModel, Field
from pydantic_settings import BaseSettings, SettingsConfigDict

class ASRConfig(BaseModel):
    engine: str = "openai"        # "whisper", "hubert", or "openai"
    hubert_model: str = "omarxadel/hubert-large-arabic-egyptian"
    model: str = "large-v3-turbo" # large-v3-turbo, small, medium, large-v2, large-v3, large-v3-turbo
    openai_model: str = "gpt-4o-mini-transcribe"
    openai_timeout: float = 15.0
    language: str = "ar"
    beam_size: int = 1
    silence_ms: int = 600           # end of speech
    segment_pause_ms: int = 250     # must stay below silence_ms
    min_segment_ms: int = 1000
    min_speech_frames: int = 3      # about 96 ms of speech before an utterance starts
    pre_roll_ms: int = 320          # audio kept from before speech was detected
    max_utterance_s: int = 15
    vad_threshold: float = 0.5

class BrainConfig(BaseModel):
    max_history: int = 10
    timeout: int = 15
    max_tool_rounds: int = 3
    max_tokens: int = 300
    system_prompt_path: str = "src/brain/prompts/system_ar.txt"

class TTSConfig(BaseModel):
    engine: str = "edge"         
    model: str = "tts-1"          # only used if engine == "openai"
    voice_id: str = "female"      # "female" or "male"
    language: str = "ar"

class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_nested_delimiter="__",
        extra="ignore",
    )

    asr: ASRConfig = Field(default_factory=ASRConfig)
    brain: BrainConfig = Field(default_factory=BrainConfig)
    tts: TTSConfig = Field(default_factory=TTSConfig)

    openai_api_key: str = ""
    openai_model: str = "gpt-5.4-mini"
    openai_api_base: str = "https://api.openai.com/v1"

    tts_api_key: str = ""          
    database_url: str = ""
    tavily_api_key: str = ""

    smtp_host: str = "smtp.gmail.com"
    smtp_port: int = 587
    smtp_user: str = ""
    smtp_password: str = ""
    email_from: str = ""

    telegram_bot_token: str = ""
    telegram_chat_id: str = ""

settings = Settings()