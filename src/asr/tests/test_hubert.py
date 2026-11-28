import sys
import time
from pathlib import Path

import av
import numpy as np
import torch
from transformers import AutoModelForCTC, AutoProcessor

MODEL_ID = "omarxadel/hubert-large-arabic-egyptian"
SAMPLES_DIR = Path(__file__).resolve().parent / "samples"
REPORT_PATH = Path(__file__).resolve().parents[1] / "report.md"
AUDIO_EXTENSIONS = {".wav", ".mp3", ".m4a", ".ogg", ".flac", ".webm"}
TARGET_SAMPLE_RATE = 16000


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


def transcribe(audio_path: Path, processor, model, device: str) -> str:
    audio = load_audio_16k_mono(audio_path)

    inputs = processor(
        audio,
        sampling_rate=TARGET_SAMPLE_RATE,
        return_tensors="pt",
        padding=True,
    )
    inputs = {key: value.to(device) for key, value in inputs.items()}

    with torch.inference_mode():
        logits = model(**inputs).logits

    predicted_ids = torch.argmax(logits, dim=-1)
    return processor.batch_decode(predicted_ids)[0].strip()


def main() -> None:
    sample_arg = sys.argv[1] if len(sys.argv) > 1 else None
    sample_path = resolve_sample_path(sample_arg)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Sample: {sample_path}", flush=True)
    print(f"Loading {MODEL_ID} on {device}...", flush=True)

    start: float | None = None
    try:
        processor = AutoProcessor.from_pretrained(MODEL_ID)
        model = AutoModelForCTC.from_pretrained(MODEL_ID)
        model.to(device)
        model.eval()

        print("Transcribing...", flush=True)
        start = time.perf_counter()
        text = transcribe(sample_path, processor, model, device)
        elapsed = time.perf_counter() - start

        print(f"Completed in {elapsed:.2f} seconds")
        print("Transcription:", text)

        append_report(
            file_name=sample_path.name,
            model=MODEL_ID,
            elapsed=elapsed,
            language="ar",
            output=text,
        )
        print(f"Appended result to {REPORT_PATH}")

    except Exception as e:
        elapsed = time.perf_counter() - start if start is not None else 0.0
        print(f"Error after {elapsed:.2f} seconds")
        print(f"{type(e).__name__}: {e}")


if __name__ == "__main__":
    main()
