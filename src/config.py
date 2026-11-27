from pydantic import BaseModel, Field
from pydantic_settings import BaseSettings, SettingsConfigDict

class ASRConfig(BaseModel):
    model: str = "large-v3"
    language: str = "ar"
    silence_ms: int = 600
    max_utterance_s: int = 15

class BrainConfig(BaseModel):
    model: str = "gemini-3.8-flash"
    max_history: int = 10
    timeout: int = 15
    max_tool_rounds: int = 3
    system_prompt_path: str = "prompts/system_ar.txt"

class TTSConfig(BaseModel):
    engine: str = "azure"
    voice_id: str = "female"
    language: str = "ar"

class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_nested_delimiter="__",
        extra="ignore"
    )

    asr: ASRConfig = Field(default_factory=ASRConfig)
    brain: BrainConfig = Field(default_factory=BrainConfig)
    tts: TTSConfig = Field(default_factory=TTSConfig)

    llm_api_key: str = Field(
        default="",
        validation_alias="GEMINI_API_KEY"
    )

    tts_api_key: str = ""

    database_url: str = ""
    tavily_api_key: str = ""

    email_sender: str = ""
    email_app_password: str = ""

    telegram_bot_token: str = ""
    telegram_chat_id: str = ""

settings = Settings()