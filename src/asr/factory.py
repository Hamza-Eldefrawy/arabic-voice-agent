from src.asr.sources import AudioSource
from src.config import ASRConfig


def build_asr(source: AudioSource, cfg: ASRConfig):
    # Import only the engine in use: loading both libraries in one process can cause DLL errors.
    if cfg.engine == "openai":
        from src.asr.openai_asr import OpenAIASR

        return OpenAIASR(source, cfg)

    if cfg.engine == "hubert":
        from src.asr.hubert import HubertASR

        return HubertASR(source, cfg)

    from src.asr.whisper import FasterWhisperASR

    return FasterWhisperASR(source, cfg)