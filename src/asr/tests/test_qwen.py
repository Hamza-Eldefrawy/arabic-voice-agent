import sys
import time

import torch
from qwen_asr import Qwen3ASRModel

from utils import (
    REPORT_PATH,
    TARGET_SAMPLE_RATE,
    append_report,
    load_audio_16k_mono,
    resolve_sample_path,
)

MODEL_ID = "Qwen/Qwen3-ASR-0.6B"  # ("Qwen/Qwen3-ASR-0.6B", "Qwen/Qwen3-ASR-1.7B")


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
