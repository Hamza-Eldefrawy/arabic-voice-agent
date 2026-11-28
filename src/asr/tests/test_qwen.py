import sys
import time
from pathlib import Path

import av
import numpy as np
import torch
from qwen_asr import Qwen3ASRModel

MODEL_ID = "Qwen/Qwen3-ASR-0.6B"  # ("Qwen/Qwen3-ASR-0.6B", "Qwen/Qwen3-ASR-1.7B")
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


def main() -> None:
    sample_arg = sys.argv[1] if len(sys.argv) > 1 else None
    language = sys.argv[2] if len(sys.argv) > 2 else None
    sample_path = resolve_sample_path(sample_arg)

    use_cuda = torch.cuda.is_available()
    device_map = "cuda:0" if use_cuda else "cpu"
    dtype = torch.bfloat16 if use_cuda else torch.float32

    print(f"Sample: {sample_path}", flush=True)
    print(f"Loading {MODEL_ID} on {device_map} ({dtype})...", flush=True)

    start: float | None = None
    try:
        model = Qwen3ASRModel.from_pretrained(
            MODEL_ID,
            dtype=dtype,
            device_map=device_map,
            max_inference_batch_size=1,
            max_new_tokens=256,
        )

        audio = load_audio_16k_mono(sample_path)

        print("Transcribing...", flush=True)
        start = time.perf_counter()
        results = model.transcribe(
            audio=(audio, TARGET_SAMPLE_RATE),
            language=language,
        )
        elapsed = time.perf_counter() - start

        detected_lang = results[0].language
        text = results[0].text.strip()

        print(f"Completed in {elapsed:.2f} seconds")
        print("Detected language:", detected_lang)
        print("Text:", text)

        append_report(
            file_name=sample_path.name,
            model=MODEL_ID,
            elapsed=elapsed,
            language=detected_lang,
            output=text,
        )
        print(f"Appended result to {REPORT_PATH}")

    except Exception as e:
        elapsed = time.perf_counter() - start if start is not None else 0.0
        print(f"Error after {elapsed:.2f} seconds")
        print(f"{type(e).__name__}: {e}")


if __name__ == "__main__":
    main()
