"""Transport-independent conversation logic.

Used by the local loop (src/main.py) and by the WebSocket server (src/server.py).
This file must NOT import sounddevice, FastAPI, or anything tied to a mic or a socket.
"""
from typing import Callable, Iterable, Iterator

from src.interfaces.schema import (
    BrainRequest,
    ConversationMessage,
    TTSRequest,
    TTSResponse,
)

SENTENCE_ENDINGS = set(".!?؟،\n")


def _cut_index(buf: str, min_chars: int) -> int | None:
    """Return the index just after the first valid sentence ending, or None."""
    for i, ch in enumerate(buf):
        if ch not in SENTENCE_ENDINGS:
            continue
        if ch == "." and buf[i - 1 : i].isdigit():
            # maybe a decimal number like 3.5
            if i + 1 >= len(buf):
                return None  # the next character is not known yet, wait for it
            if buf[i + 1].isdigit():
                continue
        # too short to speak alone: do not cut here, keep it joined with the next part
        if len(buf[: i + 1].strip()) >= min_chars:
            return i + 1
    return None


def split_into_sentences(chunks: Iterable[str], min_chars: int = 8) -> Iterator[str]:
    """Buffer the streamed LLM text and yield one sentence at a time.
    Short sentences are joined with the next one. No text is ever dropped."""
    buffer = ""
    for chunk in chunks:
        buffer += chunk
        while (cut := _cut_index(buffer, min_chars)) is not None:
            sentence, buffer = buffer[:cut].strip(), buffer[cut:]
            if sentence:
                yield sentence
    if buffer.strip():
        yield buffer.strip()


def run_turn(
    brain,
    tts,
    user_text: str,
    history: list[ConversationMessage],
    voice_id: str,
    emit: Callable[[str, TTSResponse], None],
) -> str:
    """One turn: user text in, speech out.

    emit(sentence, audio) is called for each sentence as soon as its audio is ready.
    The caller decides what emit does: play the audio, or send it over a socket.
    Returns the full reply text (empty if the Brain said nothing).
    """
    req = BrainRequest(user_message=user_text, conversation_history=history)
    reply: list[str] = []
    for sentence in split_into_sentences(chunk.text for chunk in brain.respond(req)):
        audio = tts.synthesize(TTSRequest(text=sentence, voice_id=voice_id))
        reply.append(sentence)
        emit(sentence, audio)
    return " ".join(reply)


def remember(
    history: list[ConversationMessage], user_text: str, reply: str, max_history: int
) -> list[ConversationMessage]:
    """Return the new history. Turns without a reply are not stored, so messages stay in pairs."""
    if not reply:
        return history
    history = history + [
        ConversationMessage(role="user", content=user_text),
        ConversationMessage(role="assistant", content=reply),
    ]
    return history[-max_history:]