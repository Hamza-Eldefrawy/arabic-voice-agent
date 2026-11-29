import argparse
import sys
import tempfile
import time
import wave
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.asr.sources import SAMPLE_RATE, AudioSource, FileSource, MicSource
from src.asr.whisper import FasterWhisperASR
from src.config import ASRConfig
from utils import REPORT_PATH, append_report, load_audio_16k_mono, resolve_sample_path

MODEL_SIZE = "large-v3-turbo"


def ensure_16k_mono_wav(audio_path: Path) -> tuple[Path, bool]:
    """Return a 16 kHz mono PCM16 WAV path, converting via PyAV if needed."""
    if audio_path.suffix.lower() == ".wav":
        with wave.open(str(audio_path), "rb") as wf:
            if (
                wf.getframerate() == SAMPLE_RATE
                and wf.getnchannels() == 1
                and wf.getsampwidth() == 2
            ):
                return audio_path, False

    audio = load_audio_16k_mono(audio_path)
    pcm16 = np.clip(audio * 32768.0, -32768, 32767).astype(np.int16)

    tmp = tempfile.NamedTemporaryFile(suffix=".wav", delete=False)
    tmp_path = Path(tmp.name)
    tmp.close()

    with wave.open(str(tmp_path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(SAMPLE_RATE)
        wf.writeframes(pcm16.tobytes())

    return tmp_path, True


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Test FasterWhisperASR with FileSource or MicSource.")
    parser.add_argument(
        "--source",
        choices=["file", "mic"],
        default="file",
        help="Audio source to use (default: file)",
    )
    parser.add_argument(
        "sample",
        nargs="?",
        default=None,
        help="Sample filename in samples/ or path to audio file (for --source file)",
    )
    parser.add_argument(
        "--model",
        default=MODEL_SIZE,
        help=f"Whisper model size (default: {MODEL_SIZE})",
    )
    parser.add_argument(
        "--language",
        default=None,
        help="Language code override, e.g. 'ar' or 'en' (default: auto/config)",
    )
    parser.add_argument(
        "--stream",
        action="store_true",
        help="Use listen_stream() and print partial results",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    source: AudioSource | None = None
    temp_wav: Path | None = None
    sample_label = "mic"

    if args.source == "file":
        sample_path = resolve_sample_path(args.sample)
        sample_label = sample_path.name
        wav_path, is_temp = ensure_16k_mono_wav(sample_path)
        if is_temp:
            temp_wav = wav_path
        print(f"Source: file ({sample_path})", flush=True)
        source = FileSource(str(wav_path))
    else:
        print("Source: mic (speak into your microphone...)", flush=True)
        source = MicSource()

    cfg = ASRConfig(language=args.language) if args.language else ASRConfig()
    print(f"Loading FasterWhisperASR ({args.model})...", flush=True)

    start: float | None = None
    try:
        asr = FasterWhisperASR(model_size=args.model, source=source, cfg=cfg)

        print("Listening...", flush=True)
        start = time.perf_counter()
        if args.stream:
            response = None
            for chunk in asr.listen_stream():
                response = chunk
                print(f"  [partial] {chunk.text}", flush=True)
            if response is None:
                raise RuntimeError("listen_stream() yielded no responses")
        else:
            response = asr.listen()
        elapsed = time.perf_counter() - start

        print(f"Completed in {elapsed:.2f} seconds")
        print("Detected language:", response.language)
        print("Text:", response.text)

        append_report(
            file_name=sample_label,
            model=f"faster-whisper ({args.model})",
            elapsed=elapsed,
            language=response.language,
            output=response.text,
        )
        print(f"Appended result to {REPORT_PATH}")

    except Exception as e:
        elapsed = time.perf_counter() - start if start is not None else 0.0
        print(f"Error after {elapsed:.2f} seconds")
        print(f"{type(e).__name__}: {e}")
    finally:
        if source is not None:
            source.close()
        if temp_wav is not None and temp_wav.exists():
            temp_wav.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
