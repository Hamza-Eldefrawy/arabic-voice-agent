# src/main.py
import io
import time
import wave
from typing import Iterable, Iterator
import numpy as np
import sounddevice as sd

from src.interfaces.schema import BrainRequest, TTSRequest, TTSResponse

SENTENCE_ENDINGS = {".", "!", "?", "؟", "،", "\n"}


def split_into_sentences(chunks: Iterable[str], min_chars: int = 8) -> Iterator[str]:
    """Buffers streamed LLM tokens and yields complete sentences at Arabic punctuation."""
    buffer = ""
    for chunk in chunks:
        buffer += chunk
        while any(sep in buffer for sep in SENTENCE_ENDINGS):
            # Find the earliest punctuation mark
            indices = [buffer.find(sep) for sep in SENTENCE_ENDINGS if sep in buffer]
            cut_idx = min(indices) + 1
            sentence = buffer[:cut_idx].strip()
            buffer = buffer[cut_idx:]
            if len(sentence) >= min_chars:
                yield sentence

    # Flush any remaining text after stream ends
    if buffer.strip():
        yield buffer.strip()


def play_wav(tts_response: TTSResponse) -> None:
    """Plays WAV bytes synchronously using sounddevice."""
    if not tts_response.audio:
        return

    with wave.open(io.BytesIO(tts_response.audio), "rb") as wf:
        sample_rate = wf.getframerate()
        frames = wf.readframes(wf.getnframes())
        audio_np = np.frombuffer(frames, dtype=np.int16)

    sd.play(audio_np, samplerate=sample_rate, blocking=True)


def run_voice_loop(asr, brain, tts, voice_id: str = "female", max_history: int = 10):
    """Main synchronous turn-by-turn conversation loop."""
    history = []
    print(f"=== Arabic Voice Agent Ready (Voice: {voice_id}) ===")

    while True:
        print("\n[Listening...]")
        asr_resp = asr.listen()

        # Ignore silence or background noise
        if not asr_resp.text or not asr_resp.text.strip():
            continue

        # START LATENCY CLOCK: User just finished speaking
        t_speech_end = time.perf_counter()
        print(f"User: {asr_resp.text}")

        req = BrainRequest(user_message=asr_resp.text, conversation_history=history)
        text_stream = (chunk.text for chunk in brain.respond(req))

        full_reply = []
        first_audio_played = False

        for sentence in split_into_sentences(text_stream):
            full_reply.append(sentence)
            tts_resp = tts.synthesize(TTSRequest(text=sentence, voice_id=voice_id))

            if not first_audio_played and tts_resp.audio:
                # STOP LATENCY CLOCK: First audio is ready to play
                e2e_latency = time.perf_counter() - t_speech_end
                status = "PASS (<3s)" if e2e_latency < 3.0 else "SLOW (>3s)"
                print(f"[Latency] End-of-Speech -> First Audio: {e2e_latency:.2f}s [{status}]")
                first_audio_played = True

            play_wav(tts_resp)

        # Update short-term memory & trim to last N messages
        assistant_text = " ".join(full_reply)
        history.append({"role": "user", "content": asr_resp.text})
        history.append({"role": "assistant", "content": assistant_text})
        history = history[-max_history:]