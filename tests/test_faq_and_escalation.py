# tests/test_faq_and_escalation.py
from unittest.mock import patch
import pytest

from src.config import settings
from src.interfaces.schema import BrainRequest
from src.brain.prompt_builder import PromptBuilder
from src.brain.brain import Brain
from src.brain.llm import LLM
from src.brain.tools.human_escal import escalate_to_human_now


# =====================================================================
# 1. OFFLINE UNIT TESTS (Instant & $0 Cost)
# =====================================================================

def test_prompt_builder_loads_faq_and_escalation_rules():
    pb = PromptBuilder(
        system_prompt_path=settings.brain.system_prompt_path,
        faq_path="src/brain/data/faq_policy.md",
    )
    messages = pb.build(BrainRequest(user_message="مواعيد العمل إمتى؟"))

    assert messages[0]["role"] == "system"
    system_text = messages[0]["content"]
    assert "قاعدة معرفة الشركة" in system_text
    assert "9 صباحاً" in system_text
    assert "escalate_to_human" in system_text


@patch("src.brain.tools.human_escal.send_telegram_now")
def test_human_escalation_sends_telegram_alert_and_returns_arabic_reply(mock_telegram):
    reply = escalate_to_human_now(
        customer_issue="العميل بيشتكي من خصم مالي مكرر وعايز يكلم مشرف",
        urgency="high",
    )

    mock_telegram.assert_called_once()
    sent_payload = mock_telegram.call_args.kwargs.get("message") or mock_telegram.call_args.args[0]
    assert "خصم مالي مكرر" in sent_payload
    assert "high" in sent_payload
    assert "خدمة العملاء" in reply


# =====================================================================
# 2. LIVE LLM TESTS (Verifies Grounded FAQ Answers & Escalation Trigger)
# =====================================================================

@pytest.mark.live
def test_live_llm_answers_grounded_faq_accurately():
    if not settings.openai_api_key:
        pytest.skip("OPENAI_API_KEY not set in .env")

    brain = Brain(
        llm=LLM(settings),
        memory=None,
        system_prompt_path=settings.brain.system_prompt_path,
    )

    req = BrainRequest(user_message="مواعيد الشغل عندكم إمتى وبتاخدوا إجازة إمتى؟")
    reply = "".join(chunk.text for chunk in brain.respond(req)).strip()
    print(f"\n[FAQ Grounding Reply]: {reply}")

    assert len(reply) > 0
    assert any(k in reply for k in ("9", "تسعة", "6", "ستة", "الخميس", "الجمعة"))


@pytest.mark.live
def test_live_llm_triggers_human_escalation_when_requested():
    if not settings.openai_api_key:
        pytest.skip("OPENAI_API_KEY not set in .env")

    brain = Brain(
        llm=LLM(settings),
        memory=None,
        system_prompt_path=settings.brain.system_prompt_path,
    )

    req = BrainRequest(user_message="أنا متضايق جداً وعايز أكلم موظف بشري من خدمة العملاء حالاً.")
    reply = "".join(chunk.text for chunk in brain.respond(req)).strip()
    print(f"\n[Human Escalation Reply]: {reply}")

    assert len(reply) > 0
    assert any(k in reply for k in ("خدمة العملاء", "تحويل", "ممثلي", "هيتواصل", "الدعم"))