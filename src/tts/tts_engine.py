# src/tts/tts_engine.py
import io
import math
import struct
import time
import wave
import asyncio
import threading
import edge_tts
from edge_tts.exceptions import NoAudioReceived
import miniaudio

from src.interfaces.tts import TTS
from src.interfaces.schema import TTSRequest, TTSResponse
from src.tts.normalizer import normalize_arabic_text


class MockTTS(TTS):
    """Generates a 0.25s 440Hz beep as valid WAV bytes for instant pipeline testing."""

    def __init__(self, config=None):
        self.sample_rate = getattr(config, "sample_rate", 16000)

    def synthesize(self, request: TTSRequest) -> TTSResponse:
        start = time.perf_counter()
        duration_s = 0.25
        freq = 440.0
        num_samples = int(self.sample_rate * duration_s)

        buf = io.BytesIO()
        with wave.open(buf, "wb") as wav_file:
            wav_file.setnchannels(1)
            wav_file.setsampwidth(2)
            wav_file.setframerate(self.sample_rate)
            frames = bytearray()
            for i in range(num_samples):
                sample = int(
                    16000 * math.sin(2 * math.pi * freq * i / self.sample_rate)
                )
                frames.extend(struct.pack("<h", sample))
            wav_file.writeframes(bytes(frames))

        latency_ms = (time.perf_counter() - start) * 1000
        print(f"[MockTTS] Synthesized beep in {latency_ms:.1f} ms")
        return TTSResponse(audio=buf.getvalue(), sample_rate=self.sample_rate)


class EdgeTTSService(TTS):
    """Low-latency Egyptian Arabic TTS using a persistent background event loop."""

    VOICE_MAP = {
        "female": "ar-EG-SalmaNeural",
        "male": "ar-EG-ShakirNeural",
    }

    def __init__(self, config=None):
        self.sample_rate = getattr(config, "sample_rate", 24000)
        self.rate = getattr(config, "rate", "-10%")
        self._loop = asyncio.new_event_loop()
        self._thread = threading.Thread(target=self._loop.run_forever, daemon=True)
        self._thread.start()

    # ---- voice resolution ----

    _REVERSE_MAP = {v.lower(): v for v in VOICE_MAP.values()}  # full name -> canonical

    def _resolve_voice(self, voice_id: str | None) -> str:
        """Accept 'male', 'female', or the full Edge-TTS voice name."""
        if not voice_id:
            return self.VOICE_MAP["female"]
        key = voice_id.lower()
        # short keyword like "male" / "female"
        if key in self.VOICE_MAP:
            return self.VOICE_MAP[key]
        # full edge-tts name like "ar-EG-ShakirNeural"
        if key in self._REVERSE_MAP:
            return self._REVERSE_MAP[key]
        return self.VOICE_MAP["female"]

    async def _generate_mp3_bytes(self, text: str, voice_name: str) -> bytes:
        for attempt in range(3):
            try:
                communicate = edge_tts.Communicate(text=text, voice=voice_name, rate=self.rate)
                mp3_chunks = bytearray()
                async for chunk in communicate.stream():
                    if chunk["type"] == "audio":
                        mp3_chunks.extend(chunk["data"])
                if mp3_chunks:
                    return bytes(mp3_chunks)
            except NoAudioReceived:
                if attempt == 2:
                    raise
                await asyncio.sleep(0.35 * (attempt + 1))
        raise NoAudioReceived(f"No audio received from EdgeTTS for '{text}' after retries.")

    def synthesize(self, request: TTSRequest) -> TTSResponse:
        start = time.perf_counter()
        clean_text = normalize_arabic_text(request.text)
        if not clean_text:
            return TTSResponse(audio=b"", sample_rate=self.sample_rate)

        voice_name = self._resolve_voice(request.voice_id)

        future = asyncio.run_coroutine_threadsafe(
            self._generate_mp3_bytes(clean_text, voice_name),
            self._loop,
        )
        mp3_bytes = future.result(timeout=15.0)
        decoded = miniaudio.mp3_read_s16(mp3_bytes)

        wav_buf = io.BytesIO()
        with wave.open(wav_buf, "wb") as wf:
            wf.setnchannels(decoded.nchannels)
            wf.setsampwidth(2)
            wf.setframerate(decoded.sample_rate)
            wf.writeframes(decoded.samples.tobytes())

        latency_ms = (time.perf_counter() - start) * 1000
        print(f"[TTS | {voice_name}] '{clean_text}' -> {latency_ms:.1f} ms")
        return TTSResponse(audio=wav_buf.getvalue(), sample_rate=decoded.sample_rate)

    def synthesize_stream(self, request: TTSRequest):
        """Yields decoded 24kHz 16-bit mono PCM chunks as Edge-TTS streams MP3 packets."""
        clean_text = normalize_arabic_text(request.text)
        if not clean_text:
            return

        voice_name = self._resolve_voice(request.voice_id)

        future = asyncio.run_coroutine_threadsafe(
            self._generate_mp3_bytes(clean_text, voice_name),
            self._loop,
        )
        mp3_bytes = future.result(timeout=15.0)
        decoded = miniaudio.mp3_read_s16(mp3_bytes)
        pcm_bytes = decoded.samples.tobytes()

        # Yield in 4KB playable PCM chunks
        for i in range(0, len(pcm_bytes), 4096):
            yield pcm_bytes[i : i + 4096]