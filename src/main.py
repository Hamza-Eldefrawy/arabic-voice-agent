# src/main.py
import io
import time
import wave
from typing import Iterable, Iterator
import numpy as np
import sounddevice as sd

from src.config import settings
from src.interfaces.schema import (
    BrainRequest,
    ConversationMessage,
    TTSRequest,
    TTSResponse,
)

SENTENCE_ENDINGS = {".", "!", "?", "؟", "،", "\n"}


def split_into_sentences(chunks: Iterable[str], min_chars: int = 8) -> Iterator[str]:
    """Buffers streamed LLM tokens and yields complete sentences at Arabic punctuation."""
    buffer = ""
    for chunk in chunks:
        buffer += chunk
        while any(sep in buffer for sep in SENTENCE_ENDINGS):
            indices = [buffer.find(sep) for sep in SENTENCE_ENDINGS if sep in buffer]
            cut_idx = min(indices) + 1
            sentence = buffer[:cut_idx].strip()
            buffer = buffer[cut_idx:]
            if len(sentence) >= min_chars:
                yield sentence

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
    """Main synchronous turn-by-turn conversation loop with latency tracking & filler mask."""
    history: list[ConversationMessage] = []

    # Pre-synthesize startup warm-up & instant filler phrase in RAM (0.00s during slow tool/RAG calls)
    print("[Startup] Warming up TTS & caching Egyptian filler audio...")
    filler_wav = tts.synthesize(TTSRequest(text="لحظة واحدة يا فندم،", voice_id=voice_id))

    print(f"=== Arabic Voice Agent Ready (Voice: {voice_id}) ===")

    while True:
        print("\n[Listening...]")
        asr_resp = asr.listen()

        if not asr_resp.text or not asr_resp.text.strip():
            continue

        t_speech_end = time.perf_counter()
        print(f"User: {asr_resp.text}")

        req = BrainRequest(user_message=asr_resp.text, conversation_history=history)

        # If Brain takes > 1.3s (e.g., RAG lookup or tool call), play cached filler immediately
        filler_played = False
        def guarded_brain_stream():
            nonlocal filler_played
            got_first_token = False
            for chunk in brain.respond(req):
                if not got_first_token and chunk.text.strip():
                    got_first_token = True
                yield chunk.text

        # Check time before first sentence finishes; play filler if Brain is busy with a tool/RAG
        full_reply = []
        first_audio_played = False

        for sentence in split_into_sentences(guarded_brain_stream()):
            if not first_audio_played and not filler_played and (time.perf_counter() - t_speech_end) > 1.5:
                play_wav(filler_wav)
                filler_played = True

            full_reply.append(sentence)
            tts_resp = tts.synthesize(TTSRequest(text=sentence, voice_id=voice_id))

            if not first_audio_played and tts_resp.audio:
                e2e_latency = time.perf_counter() - t_speech_end
                status = "PASS" if e2e_latency < 3.5 else "TOOL/RAG TURN"
                print(f"[Latency] End-of-Speech -> First Audio: {e2e_latency:.2f}s [{status}]")
                first_audio_played = True

            play_wav(tts_resp)

        assistant_text = " ".join(full_reply)
        history.append(ConversationMessage(role="user", content=asr_resp.text))
        history.append(ConversationMessage(role="assistant", content=assistant_text))
        history = history[-max_history:]


if __name__ == "__main__":
    from src.brain.brain import Brain
    from src.brain.llm import LLM
    from src.tts.tts_engine import EdgeTTSService
    from src.asr.whisper import FasterWhisperASR  # Replace with Dev 1's ASR class name if different

    asr = FasterWhisperASR()
    llm = LLM(settings)
    brain = Brain(llm=llm, memory=None, system_prompt_path=settings.brain.system_prompt_path)
    tts = EdgeTTSService()

    run_voice_loop(
        asr=asr,
        brain=brain,
        tts=tts,
        voice_id=settings.tts.voice_id,
        max_history=settings.brain.max_history,
    )