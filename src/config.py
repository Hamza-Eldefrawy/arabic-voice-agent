from pydantic import BaseModel, Field
from pydantic_settings import BaseSettings, SettingsConfigDict

class ASRConfig(BaseModel):
    model: str = "large-v3"
    language: str = "ar"
    silence_ms: int = 600
    max_utterance_s: int = 15

class BrainConfig(BaseModel):
    max_history: int = 10
    timeout: int = 15
    max_tool_rounds: int = 3
    max_tokens: int = 300
    system_prompt_path: str = "src/brain/prompts/system_ar.txt"

class TTSConfig(BaseModel):
    engine: str = "openai"
    model: str = "tts-1"
    voice_id: str = "female"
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