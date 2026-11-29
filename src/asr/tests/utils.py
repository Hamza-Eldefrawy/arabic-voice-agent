from pathlib import Path

import av
import numpy as np

SAMPLES_DIR = Path(__file__).resolve().parent / "samples"
REPORT_PATH = Path(__file__).resolve().parents[1] / "report.md"
AUDIO_EXTENSIONS = {".wav", ".mp3", ".m4a", ".ogg", ".flac", ".webm"}
TARGET_SAMPLE_RATE = 16000


def resolve_sample_path(arg: str | None) -> Path:
    """Resolve a sample audio path from a CLI arg or pick the first file in samples/."""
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


def load_audio_16k_mono(audio_path: Path) -> np.ndarray:
    """Decode any audio file (including .m4a) to a 16 kHz mono float32 array."""
    resampler = av.AudioResampler(
        format="flt",
        layout="mono",
        rate=TARGET_SAMPLE_RATE,
    )
    chunks: list[np.ndarray] = []

    with av.open(str(audio_path)) as container:
        audio_stream = next(
            (s for s in container.streams if s.type == "audio"),
            None,
        )
        if audio_stream is None:
            raise ValueError(f"No audio stream found in '{audio_path}'")

        for frame in container.decode(audio_stream):
            for resampled in resampler.resample(frame):
                chunks.append(resampled.to_ndarray().reshape(-1))

        for resampled in resampler.resample(None):
            chunks.append(resampled.to_ndarray().reshape(-1))

    if not chunks:
        raise ValueError(f"Decoded audio is empty for '{audio_path}'")

    return np.concatenate(chunks).astype(np.float32)


def append_report(
    file_name: str, model: str, elapsed: float, language: str | None, output: str
) -> None:
    """Append a transcription benchmark row to src/asr/report.md."""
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
