# tests/test_full_e2e_pipeline.py
import csv
import time
from pathlib import Path
import pytest
import sounddevice as sd

from src.config import settings
from src.interfaces.schema import (
    ASRRequest,
    BrainRequest,
    ConversationMessage,
    TTSRequest,
)
from src.asr.factory import build_asr
from src.brain.brain import Brain
from src.brain.llm import LLM
from src.tts.tts_engine import EdgeTTSService
from src.main import split_into_sentences

# Set to True to hear the agent's spoken responses live during the benchmark
PLAY_AUDIO = True


@pytest.mark.live
def test_full_end_to_end_asr_brain_tts_pipeline():
    """
    Full 3-Module Integration & Latency Benchmark:
    Spoken Egyptian Arabic Audio -> ASR (transcribe) -> Brain (FAQ + Streaming) -> Splitter -> EdgeTTS Stream
    """
    if not settings.openai_api_key:
        pytest.skip("OPENAI_API_KEY not set in .env")

    # source=None because we pass WAV bytes directly via ASRRequest
    asr = build_asr(source=None, cfg=settings.asr)
    tts = EdgeTTSService()
    llm = LLM(settings)
    brain = Brain(
        llm=llm,
        memory=None,
        system_prompt_path=settings.brain.system_prompt_path,
    )

    # Warm up Edge-TTS connection once before timing
    tts.synthesize(TTSRequest(text="أهلاً", voice_id="female"))

    customer_utterances = [
        "السلام عليكم، مواعيد العمل عندكم إمتى؟",
        "طب وتكلفة الشحن جوه القاهرة كام؟",
        "تمام، عايز أكلم موظف من خدمة العملاء لو سمحت.",
    ]

    # Cache spoken Egyptian Arabic WAV fixtures on disk so subsequent runs skip fixture synthesis
    fixture_dir = Path("tests/fixtures")
    fixture_dir.mkdir(parents=True, exist_ok=True)

    spoken_fixtures = []
    for idx, text in enumerate(customer_utterances):
        wav_path = fixture_dir / f"customer_turn_{idx + 1}.wav"
        if not wav_path.exists():
            time.sleep(0.5)
            wav_bytes = tts.synthesize(TTSRequest(text=text, voice_id="male")).audio
            wav_path.write_bytes(wav_bytes)
        spoken_fixtures.append((text, wav_path.read_bytes()))

    Path("benchmarks").mkdir(exist_ok=True)
    csv_path = Path("benchmarks/full_e2e_pipeline.csv")
    history: list[ConversationMessage] = []
    e2e_latencies: list[float] = []

    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow([
            "expected_text",
            "asr_transcript",
            "first_clause",
            "asr_s",
            "brain_ttft_s",
            "tts_ttfa_s",
            "total_e2e_s",
        ])

        for expected_text, user_wav in spoken_fixtures:
            # 1. START E2E CLOCK (User finishes speaking)
            t_speech_end = time.perf_counter()

            # 2. MODULE 1: ASR (WAV Bytes -> Arabic Text)
            asr_resp = asr.transcribe(ASRRequest(audio=user_wav))
            transcript = (asr_resp.text or "").strip()
            t_asr_done = time.perf_counter()
            asr_dur = t_asr_done - t_speech_end
            assert len(transcript) > 0, f"ASR returned empty transcript for: {expected_text}"

            # 3. MODULE 3: Brain Streaming (Arabic Text -> Streamed Tokens)
            req = BrainRequest(user_message=transcript, conversation_history=history)
            brain_ttft = None

            def tracked_brain_stream():
                nonlocal brain_ttft
                for chunk in brain.respond(req):
                    if brain_ttft is None and chunk.text.strip():
                        brain_ttft = time.perf_counter() - t_asr_done
                    yield chunk.text

            # 4. MODULE 5: Sentence Splitter + Streaming EdgeTTS -> Speaker Playback
            full_reply = []
            first_clause = ""
            tts_ttfa = None
            total_e2e = None

            stream_out = (
                sd.RawOutputStream(samplerate=tts.sample_rate, channels=1, dtype="int16")
                if PLAY_AUDIO else None
            )
            if stream_out:
                stream_out.start()

            try:
                for idx, sentence in enumerate(split_into_sentences(tracked_brain_stream())):
                    full_reply.append(sentence)
                    t_tts_start = time.perf_counter()
                    got_first_chunk = False

                    for pcm_chunk in tts.synthesize_stream(TTSRequest(text=sentence, voice_id="female")):
                        if not got_first_chunk:
                            got_first_chunk = True
                            if idx == 0:
                                first_clause = sentence
                                tts_ttfa = time.perf_counter() - t_tts_start
                                total_e2e = time.perf_counter() - t_speech_end

                        if stream_out:
                            aligned = pcm_chunk[: len(pcm_chunk) - (len(pcm_chunk) % 2)]
                            if aligned:
                                stream_out.write(aligned)
            finally:
                if stream_out:
                    stream_out.stop()
                    stream_out.close()

            assistant_reply = " ".join(full_reply)
            history.append(ConversationMessage(role="user", content=transcript))
            history.append(ConversationMessage(role="assistant", content=assistant_reply))
            history = history[-settings.brain.max_history:]

            e2e_latencies.append(total_e2e)
            writer.writerow([
                expected_text,
                transcript,
                first_clause,
                f"{asr_dur:.3f}",
                f"{brain_ttft:.3f}",
                f"{tts_ttfa:.3f}",
                f"{total_e2e:.3f}",
            ])

            print(
                f"\nTurn Input   : {expected_text}\n"
                f"ASR Output   : {transcript}\n"
                f"First Clause : {first_clause}\n"
                f"Stages       : ASR={asr_dur:.2f}s | Brain TTFT={brain_ttft:.2f}s | TTS TTFA={tts_ttfa:.2f}s | Total E2E={total_e2e:.2f}s"
            )

    avg_e2e = sum(e2e_latencies) / len(e2e_latencies)
    print(f"\n[Full E2E Pipeline Benchmark] Average End-to-End Latency: {avg_e2e:.2f}s")
    assert avg_e2e < 3.5, f"Average Full E2E latency {avg_e2e:.2f}s exceeded SLA!"