# tests/test_brainWithtts.py
import csv
import io
import time
import wave
from pathlib import Path
import pytest

from src.config import settings
from src.interfaces.schema import (
    BrainRequest,
    ConversationMessage,
    TTSRequest,
)
from src.brain.brain import Brain
from src.brain.llm import LLM
from src.tts.normalizer import normalize_arabic_text
from src.tts.tts_engine import MockTTS, EdgeTTSService
from src.main import split_into_sentences

# Set to True if you want to hear the generated responses through your speakers
PLAY_AUDIO = True


# =====================================================================
# 1. UNIT TESTS (Offline & Instant — Block 4 & 5 Core Logic)


def test_arabic_normalizer_cleans_markdown_and_symbols():
    raw = "**أهلاً بيك**، الخصم النهاردة 25% و السعر 100$!"
    cleaned = normalize_arabic_text(raw)
    assert "*" not in cleaned
    assert "%" not in cleaned
    assert "$" not in cleaned
    assert "في المية" in cleaned
    assert "دولار" in cleaned


def test_sentence_splitter_streams_on_arabic_punctuation():
    streamed_tokens = [
        "أهلاً ",
        "يا فندم، ",
        "مواعيد العمل ",
        "من 9 الصبح ",
        "لحد 5 المغرب. ",
        "أقدر أساعدك ",
        "في حاجة تانية؟",
    ]
    sentences = list(split_into_sentences((t for t in streamed_tokens), min_chars=5))

    assert sentences == [
        "أهلاً يا فندم،",
        "مواعيد العمل من 9 الصبح لحد 5 المغرب.",
        "أقدر أساعدك في حاجة تانية؟",
    ]


def test_mock_tts_returns_valid_wav_contract():
    tts = MockTTS()
    resp = tts.synthesize(TTSRequest(text="اختبار الصوت", voice_id="female"))

    assert isinstance(resp.audio, bytes)
    assert len(resp.audio) > 44
    assert resp.sample_rate == 16000

    with wave.open(io.BytesIO(resp.audio), "rb") as wf:
        assert wf.getnchannels() == 1
        assert wf.getsampwidth() == 2
        assert wf.getframerate() == resp.sample_rate


# =====================================================================
# 2. INTEGRATION: BRAIN CONFIRMATION STATE MACHINE + TTS (Offline)
# =====================================================================


class FakeLLMWithPendingAction:
    """Simulates Dev 2's LLM preparing a pending email action in RAM."""

    def __init__(self):
        self.pending_action = None

    def stream_response(self, messages):
        self.pending_action = {
            "tool_name": "send_email",
            "arguments": {
                "receiver_email": "client@example.com",
                "subject": "تأكيد الطلب",
                "message": "تم تأكيد طلبك بنجاح.",
            },
        }
        yield "تحب أبعت الإيميل ده "
        yield "لـ client@example.com؟"


def test_brain_confirmation_rejection_flow_with_tts():
    fake_llm = FakeLLMWithPendingAction()
    brain = Brain(
        llm=fake_llm,
        memory=None,
        system_prompt_path=settings.brain.system_prompt_path,
    )
    tts = MockTTS()

    # Turn 1: Agent asks for confirmation
    req1 = BrainRequest(user_message="ابعتلي إيميل بالتأكيد")
    sentences_1 = list(split_into_sentences(c.text for c in brain.respond(req1)))
    assert len(sentences_1) >= 1
    assert brain.pending_action is not None

    audio_1 = tts.synthesize(TTSRequest(text=sentences_1[0], voice_id="female"))
    assert len(audio_1.audio) > 44

    # Turn 2: User rejects in Egyptian dialect ("لا الغيه")
    req2 = BrainRequest(user_message="لا الغيه")
    sentences_2 = list(split_into_sentences(c.text for c in brain.respond(req2)))
    assert "إلغاء" in " ".join(sentences_2)
    assert brain.pending_action is None


# =====================================================================
# 3. LIVE INTEGRATION & LATENCY BENCHMARK (Blocks 3 -> 4 -> 5)


@pytest.mark.live
@pytest.mark.parametrize("voice_id", ["female", "male"])
def test_edge_tts_male_and_female_voices(voice_id):
    tts = EdgeTTSService()
    t0 = time.perf_counter()
    resp = tts.synthesize(
        TTSRequest(text="أهلاً بيك يا فندم، تحت أمرك.", voice_id=voice_id)
    )
    elapsed = time.perf_counter() - t0

    assert len(resp.audio) > 1000
    assert resp.sample_rate in (16000, 24000)
    print(f"\n[Benchmark | EdgeTTS {voice_id}] Time-to-Audio: {elapsed:.2f}s")


@pytest.mark.live
def test_full_blocks_3_4_5_end_to_end_latency():
    """
    Runs real Brain (OpenAI) -> Sentence Splitter -> Streaming EdgeTTSService
    and logs true Time-to-First-Audio metrics to benchmarks/pipeline_3_4_5.csv.
    """
    if not settings.openai_api_key:
        pytest.skip("OPENAI_API_KEY not set in .env")

    import sounddevice as sd

    tts = EdgeTTSService()
    tts.synthesize(TTSRequest(text="أهلاً", voice_id="female"))

    llm = LLM(settings)
    brain = Brain(
        llm=llm,
        memory=None,
        system_prompt_path=settings.brain.system_prompt_path,
    )

    test_prompts = [
        "أهلاً بيك، إزيك النهاردة؟",
        "لو سمحت عندي مشكلة في الطلب بتاعي.",
        "شكراً جداً على مساعدتك.",
    ]

    Path("benchmarks").mkdir(exist_ok=True)
    csv_path = Path("benchmarks/pipeline_3_4_5.csv")
    history: list[ConversationMessage] = []
    e2e_times: list[float] = []

    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(
            ["prompt", "first_sentence", "brain_ttft_s", "tts_ttfa_s", "total_e2e_s"]
        )

        for prompt in test_prompts:
            t_speech_end = time.perf_counter()
            req = BrainRequest(user_message=prompt, conversation_history=history)

            brain_ttft = None

            def tracked_brain_stream():
                nonlocal brain_ttft
                for chunk in brain.respond(req):
                    if brain_ttft is None and chunk.text.strip():
                        brain_ttft = time.perf_counter() - t_speech_end
                    yield chunk.text

            full_reply = []
            first_audio_e2e = None
            tts_ttfa = None
            first_sentence = ""

            stream_out = (
                sd.RawOutputStream(
                    samplerate=tts.sample_rate, channels=1, dtype="int16"
                )
                if PLAY_AUDIO
                else None
            )
            if stream_out:
                stream_out.start()

            try:
                for idx, sentence in enumerate(
                    split_into_sentences(tracked_brain_stream())
                ):
                    full_reply.append(sentence)
                    t_tts_start = time.perf_counter()
                    got_first_chunk = False

                    for pcm_chunk in tts.synthesize_stream(
                        TTSRequest(text=sentence, voice_id="female")
                    ):
                        if not got_first_chunk:
                            got_first_chunk = True
                            if idx == 0:
                                first_sentence = sentence
                                tts_ttfa = time.perf_counter() - t_tts_start
                                first_audio_e2e = time.perf_counter() - t_speech_end

                        if stream_out:
                            aligned = pcm_chunk[: len(pcm_chunk) - (len(pcm_chunk) % 2)]
                            if aligned:
                                stream_out.write(aligned)
            finally:
                if stream_out:
                    stream_out.stop()
                    stream_out.close()

            assistant_reply = " ".join(full_reply)
            history.append(ConversationMessage(role="user", content=prompt))
            history.append(
                ConversationMessage(role="assistant", content=assistant_reply)
            )
            history = history[-settings.brain.max_history :]

            e2e_times.append(first_audio_e2e)
            writer.writerow(
                [
                    prompt,
                    first_sentence,
                    f"{brain_ttft:.3f}",
                    f"{tts_ttfa:.3f}",
                    f"{first_audio_e2e:.3f}",
                ]
            )
            print(
                f"\nPrompt: {prompt}\n"
                f"  First Clause : {first_sentence}\n"
                f"  Brain TTFT   : {brain_ttft:.2f}s | TTS TTFA: {tts_ttfa:.2f}s | True E2E: {first_audio_e2e:.2f}s"
            )

    avg_e2e = sum(e2e_times) / len(e2e_times)
    print(
        f"\n[Benchmark Summary] Average E2E Latency across {len(e2e_times)} turns: {avg_e2e:.2f}s"
    )
    assert avg_e2e < 3.5, f"Average E2E latency {avg_e2e:.2f}s exceeded 3.5s SLA!"
