import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.asr.whisper import FasterWhisperASR
from src.interfaces.schema import ASRRequest

SAMPLES_DIR = Path(__file__).resolve().parent / "samples"
REPORT_PATH = Path(__file__).resolve().parents[1] / "report.md"
AUDIO_EXTENSIONS = {".wav", ".mp3", ".m4a", ".ogg", ".flac", ".webm"}
MODEL_SIZE = "large-v3-turbo"  # ("large-v3-turbo", "tiny", "base", "small", "medium", "large")

def resolve_sample_path(arg: str | None) -> Path:
    if arg:
        candidate = Path(arg)
        if candidate.is_file():
            return candidate
        in_samples = SAMPLES_DIR / arg
        if in_samples.is_file():
            return in_samples
        raise FileNotFoundError(
            f"Sample file not found: '{arg}' (also checked '{in_samples}')"
        )

    if not SAMPLES_DIR.is_dir():
        raise FileNotFoundError(
            f"Samples directory '{SAMPLES_DIR}' does not exist. "
            "Create it and add an audio file, or pass a file path as an argument."
        )

    for path in sorted(SAMPLES_DIR.iterdir()):
        if path.is_file() and path.suffix.lower() in AUDIO_EXTENSIONS:
            return path

    raise FileNotFoundError(
        f"No audio files ({', '.join(sorted(AUDIO_EXTENSIONS))}) found in '{SAMPLES_DIR}'."
    )


def append_report(file_name: str, model: str, elapsed: float, language: str | None, output: str) -> None:
    needs_header = not REPORT_PATH.exists() or REPORT_PATH.stat().st_size == 0
    clean_output = output.replace("|", "\\|").replace("\r\n", " ").replace("\n", " ")
    lang = language or "-"
    row = f"| {file_name} | {model} | {elapsed:.2f}s | {lang} | {clean_output} |\n"

    with REPORT_PATH.open("a", encoding="utf-8") as f:
        if needs_header:
            f.write("# ASR Test Report\n\n")
            f.write("| File | Model | Time | Language | Output |\n")
            f.write("| --- | --- | --- | --- | --- |\n")
        f.write(row)


def main() -> None:
    sample_arg = sys.argv[1] if len(sys.argv) > 1 else None
    language = sys.argv[2] if len(sys.argv) > 2 else None

    sample_path = resolve_sample_path(sample_arg)
    audio_bytes = sample_path.read_bytes()
    audio_format = sample_path.suffix.lstrip(".").lower() or "wav"

    print(f"Sample: {sample_path} ({len(audio_bytes)} bytes)", flush=True)
    print("Loading FasterWhisperASR...", flush=True)

    start: float | None = None
    try:
        asr = FasterWhisperASR(model_size=MODEL_SIZE)
        request = ASRRequest(
            audio=audio_bytes,
            audio_format=audio_format,
            language=language,
        )

        print("Transcribing...", flush=True)
        start = time.perf_counter()
        response = asr.transcribe(request)
        elapsed = time.perf_counter() - start

        print(f"Completed in {elapsed:.2f} seconds")
        print("Detected language:", response.language)
        print("Text:", response.text)

        append_report(
            file_name=sample_path.name,
            model=f"faster-whisper ({asr.model_size})",
            elapsed=elapsed,
            language=response.language,
            output=response.text,
        )
        print(f"Appended result to {REPORT_PATH}")

    except Exception as e:
        elapsed = time.perf_counter() - start if start is not None else 0.0
        print(f"Error after {elapsed:.2f} seconds")
        print(f"{type(e).__name__}: {e}")


if __name__ == "__main__":
    main()
