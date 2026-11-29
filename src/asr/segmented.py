import logging
import threading
import time
from abc import abstractmethod
from collections import deque
from concurrent.futures import Future, ThreadPoolExecutor
from typing import Iterator

import numpy as np

from src.asr.sources import FRAME_BYTES, SAMPLE_RATE, AudioSource
from src.asr.vad import SileroVAD
from src.config import ASRConfig
from src.interfaces.asr import ASR
from src.interfaces.schema import ASRResponse

logger = logging.getLogger(__name__)

FRAME_MS = FRAME_BYTES // 2 * 1000 // SAMPLE_RATE  # 32 ms
CONTEXT_CHARS = 200  # previous text passed to the model as a prompt (if the model supports it)


class SegmentedASR(ASR):
    """Everything that does not depend on the model:
    audio frames -> VAD -> utterance -> segments -> background worker.

    A subclass only has to implement:
        _decode(audio, prompt) -> str     (float32 mono 16 kHz array in, text out)
        transcribe(request)    -> ASRResponse   (WAV bytes in, for tests)
    """

    uses_context = False  # True if the model can use the previous text as a prompt

    def __init__(self, source: AudioSource, cfg: ASRConfig | None = None):
        self.source = source
        self.cfg = cfg or ASRConfig()
        self.vad = SileroVAD(self.cfg.vad_threshold)

        self.pool = ThreadPoolExecutor(max_workers=1)  # one worker: ordered, one model call at a time
        self._model_lock = threading.Lock()  # subclasses use it around every model call
        self._ctx = ""
        self.last_speech_at = 0.0  # time.perf_counter() of the last frame that had speech

    # ------------------------------------------------------------------ public

    def listen(self) -> ASRResponse:
        """Block until one utterance is done and return its full text."""
        final = ASRResponse(text="", language=self.cfg.language)
        for final in self.listen_stream():
            pass
        return final

    def listen_stream(self) -> Iterator[ASRResponse]:
        """Yield the growing text (is_final=False) as segments finish, then one
        is_final=True response with the full text. Do not do slow work between
        yields: frames keep queueing up while the consumer is busy."""
        cfg = self.cfg
        min_run = cfg.min_speech_frames
        pre_roll: deque[bytes] = deque(maxlen=cfg.pre_roll_ms // FRAME_MS + min_run)

        self.source.flush()
        self.vad.reset()
        self._ctx = ""

        futures: list[Future] = []
        parts: list[str] = []
        emitted = 0

        started = False
        speech_run = 0       # consecutive speech frames before the utterance starts
        seg: list[bytes] = []
        seg_speech = 0       # speech frames in the current segment
        silence_ms = 0
        utterance_ms = 0

        try:
            while True:
                frame = self.source.read()
                if frame is None or len(frame) != FRAME_BYTES:
                    continue
                speech = self.vad.is_speech(frame)

                # waiting for the user to start talking
                if not started:
                    pre_roll.append(frame)  # keeps the first syllable from being clipped
                    speech_run = speech_run + 1 if speech else 0
                    if speech_run >= min_run:
                        started = True
                        seg = list(pre_roll)
                        seg_speech = speech_run
                        utterance_ms = len(seg) * FRAME_MS
                    continue

                seg.append(frame)
                utterance_ms += FRAME_MS
                if speech:
                    seg_speech += 1
                    silence_ms = 0
                    self.last_speech_at = time.perf_counter()
                else:
                    silence_ms += FRAME_MS

                # short pause inside the utterance: close the segment, decode it in the background
                if (
                    not speech
                    and seg_speech >= min_run
                    and silence_ms >= cfg.segment_pause_ms
                    and len(seg) * FRAME_MS >= cfg.min_segment_ms
                ):
                    futures.append(self.pool.submit(self._run, seg))
                    seg, seg_speech = [], 0

                # emit finished segments, in order
                while emitted < len(futures) and futures[emitted].done():
                    text = self._result(futures[emitted])
                    emitted += 1
                    if text:
                        parts.append(text)
                        yield ASRResponse(
                            text=" ".join(parts), language=cfg.language, is_final=False
                        )

                # end of speech (or hard cap)
                if silence_ms >= cfg.silence_ms or utterance_ms >= cfg.max_utterance_s * 1000:
                    break

            # last, still-open segment (skipped if it holds only silence/noise)
            if seg_speech >= min_run:
                futures.append(self.pool.submit(self._run, seg))

            for fut in futures[emitted:]:
                text = self._result(fut)
                if text:
                    parts.append(text)

            yield ASRResponse(text=" ".join(parts).strip(), language=cfg.language, is_final=True)
        finally:
            for fut in futures:  # if the consumer stopped early or the source closed
                fut.cancel()

    def close(self) -> None:
        self.pool.shutdown(wait=False, cancel_futures=True)
        self.source.close()

    # --------------------------------------------------------- for subclasses

    @abstractmethod
    def _decode(self, audio: np.ndarray, prompt: str = "") -> str:
        """Float32 mono 16 kHz samples in (values between -1 and 1), text out.
        Must take self._model_lock around the model call."""

    # ---------------------------------------------------------------- internal

    def _run(self, frames: list[bytes]) -> str:
        """Runs on the worker thread."""
        audio = np.frombuffer(b"".join(frames), dtype=np.int16).astype(np.float32) / 32768.0
        prompt = self._ctx if self.uses_context else ""
        text = self._decode(audio, prompt)
        if text and self.uses_context:
            self._ctx = (self._ctx + " " + text)[-CONTEXT_CHARS:]
        return text

    @staticmethod
    def _result(fut: Future) -> str:
        try:
            return fut.result()
        except Exception:
            logger.exception("segment transcription failed")
            return ""