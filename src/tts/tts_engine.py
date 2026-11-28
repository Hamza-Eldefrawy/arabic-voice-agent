# src/tts/tts_engine.py
import io
import math
import struct
import time
import wave
import asyncio
import edge_tts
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
            wav_file.setsampwidth(2)  # 16-bit PCM
            wav_file.setframerate(self.sample_rate)
            frames = bytearray()
            for i in range(num_samples):
                sample = int(16000 * math.sin(2 * math.pi * freq * i / self.sample_rate))
                frames.extend(struct.pack("<h", sample))
            wav_file.writeframes(bytes(frames))

        latency_ms = (time.perf_counter() - start) * 1000
        print(f"[MockTTS] Synthesized beep in {latency_ms:.1f} ms")
        return TTSResponse(audio=buf.getvalue(), sample_rate=self.sample_rate)


class EdgeTTSService(TTS):
    """Real Arabic TTS supporting Egyptian Male & Female voices (no ffmpeg required)."""

    VOICE_MAP = {
        "female": "ar-EG-SalmaNeural",
        "male": "ar-EG-ShakirNeural",
    }

    def __init__(self, config=None):
        self.sample_rate = getattr(config, "sample_rate", 24000)
        self.rate = getattr(config, "rate", "+5%")

    async def _generate_mp3_bytes(self, text: str, voice_name: str) -> bytes:
        communicate = edge_tts.Communicate(text=text, voice=voice_name, rate=self.rate)
        mp3_chunks = bytearray()
        async for chunk in communicate.stream():
            if chunk["type"] == "audio":
                mp3_chunks.extend(chunk["data"])
        return bytes(mp3_chunks)

    def synthesize(self, request: TTSRequest) -> TTSResponse:
        start = time.perf_counter()
        clean_text = normalize_arabic_text(request.text)
        if not clean_text:
            return TTSResponse(audio=b"", sample_rate=self.sample_rate)

        voice_name = self.VOICE_MAP.get(request.voice_id.lower(), self.VOICE_MAP["female"])

        # 1. Fetch MP3 bytes from Edge-TTS
        mp3_bytes = asyncio.run(self._generate_mp3_bytes(clean_text, voice_name))

        # 2. Decode MP3 bytes directly to 16-bit PCM in memory via miniaudio
        decoded = miniaudio.mp3_read_s16(mp3_bytes)

        # 3. Wrap raw PCM in a standard WAV header using Python's built-in wave module
        wav_buf = io.BytesIO()
        with wave.open(wav_buf, "wb") as wf:
            wf.setnchannels(decoded.nchannels)
            wf.setsampwidth(2)  # 16-bit signed integer
            wf.setframerate(decoded.sample_rate)
            wf.writeframes(decoded.samples.tobytes())

        latency_ms = (time.perf_counter() - start) * 1000
        print(f"[TTS | {voice_name}] '{clean_text}' -> {latency_ms:.1f} ms")
        return TTSResponse(audio=wav_buf.getvalue(), sample_rate=decoded.sample_rate)