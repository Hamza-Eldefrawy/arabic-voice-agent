"""Audio sources for the ASR.

Contract: every frame is PCM16 little-endian, mono, 16 kHz, exactly 512 samples
(1024 bytes, 32 ms). That is the frame size Silero VAD expects at 16 kHz.
"""
import queue
import wave
from abc import ABC, abstractmethod

SAMPLE_RATE = 16000
FRAME_SAMPLES = 512
FRAME_BYTES = FRAME_SAMPLES * 2


class AudioSource(ABC):
    @abstractmethod
    def read(self) -> bytes | None:
        """Return one frame, or None if nothing arrived within the timeout.
        Raise ConnectionError / EOFError when the source is closed."""

    def flush(self) -> None:
        """Drop buffered audio (e.g. what was captured while the agent spoke)."""

    def close(self) -> None:
        pass


class QueueSource(AudioSource):
    """Fed by the WebSocket handler (or any producer) through push()."""

    def __init__(self, maxsize: int = 500):  # 500 frames = 16 s
        self.q: queue.Queue = queue.Queue(maxsize)
        self._buf = b""

    def push(self, data: bytes) -> None:
        """Accepts chunks of any size and re-cuts them into 1024-byte frames."""
        self._buf += data
        while len(self._buf) >= FRAME_BYTES:
            frame, self._buf = self._buf[:FRAME_BYTES], self._buf[FRAME_BYTES:]
            try:
                self.q.put_nowait(frame)
            except queue.Full:
                pass  # drop instead of blocking the producer

    def read(self) -> bytes | None:
        try:
            frame = self.q.get(timeout=1.0)
        except queue.Empty:
            return None
        if frame is None:  # close sentinel
            raise ConnectionError("audio source closed")
        return frame

    def flush(self) -> None:
        try:
            while True:
                self.q.get_nowait()
        except queue.Empty:
            pass

    def close(self) -> None:
        self.q.put(None)


class MicSource(QueueSource):
    """Local microphone for development. Use headphones, there is no echo cancellation."""

    def __init__(self, device=None):
        super().__init__()
        import sounddevice as sd

        self._stream = sd.RawInputStream(
            samplerate=SAMPLE_RATE,
            channels=1,
            dtype="int16",
            blocksize=FRAME_SAMPLES,
            device=device,
            callback=self._on_audio,
        )
        self._stream.start()

    def _on_audio(self, indata, frames, time, status) -> None:
        self.push(bytes(indata))

    def close(self) -> None:
        self._stream.stop()
        self._stream.close()
        super().close()


class FileSource(AudioSource):
    """Plays a 16 kHz mono PCM16 WAV file, then silence, then raises EOFError.
    For tests and benchmarks without a mic."""

    def __init__(self, path: str, trailing_silence_s: float = 1.5):
        with wave.open(path, "rb") as w:
            assert w.getframerate() == SAMPLE_RATE, "WAV must be 16 kHz"
            assert w.getnchannels() == 1, "WAV must be mono"
            assert w.getsampwidth() == 2, "WAV must be 16-bit"
            pcm = w.readframes(w.getnframes())
        pcm += b"\x00" * (int(trailing_silence_s * SAMPLE_RATE) * 2)
        self._frames = [
            pcm[i : i + FRAME_BYTES] for i in range(0, len(pcm) - FRAME_BYTES + 1, FRAME_BYTES)
        ]
        self._i = 0

    def read(self) -> bytes | None:
        if self._i >= len(self._frames):
            raise EOFError("end of file")
        frame = self._frames[self._i]
        self._i += 1
        return frame