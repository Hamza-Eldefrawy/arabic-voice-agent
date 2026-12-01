"""FastAPI WebSocket server: browser audio in -> ASR -> Brain -> TTS -> audio out.

Run from the repo root, with ONE worker and without --reload:
    uvicorn src.server:app --host 0.0.0.0 --port 8000

Protocol (one WebSocket, /ws)
  client -> server
    binary : PCM16 little-endian, mono, 16 kHz audio (chunks of any size)
    text   : {"type": "config", "voice": "male"}
             {"type": "playback_done"}   (sent after turn_end, when the client finished playing)
  server -> client
    binary : one WAV file per sentence
    text   : {"type": "status", "state": "listening" | "thinking"}
             {"type": "transcript", "text": "...", "final": true | false}
             {"type": "reply", "text": "<sentence>"}
             {"type": "turn_end"}        (no more audio for this turn)
             {"type": "error", "message": "..."}
"""
import asyncio
import json
import logging
import threading
from contextlib import asynccontextmanager

from fastapi import FastAPI, WebSocket

from src.asr.factory import build_asr
from src.asr.sources import QueueSource
from src.config import settings
from src.interfaces.schema import ConversationMessage
from src.pipeline import remember, run_turn
from pathlib import Path
from fastapi.staticfiles import StaticFiles

logging.basicConfig(level=logging.INFO)
log = logging.getLogger("server")

@asynccontextmanager
async def lifespan(app: FastAPI):
    # The models load once, here. This can take a while, and the server accepts no connection until it ends.
    from src.brain.brain import Brain
    from src.brain.llm import LLM
    from src.tts.tts_engine import EdgeTTSService

    app.state.asr = build_asr(QueueSource(), settings.asr)
    llm = LLM(settings)
    app.state.brain = Brain(
        llm=llm,
        memory=None,
        system_prompt_path=settings.brain.system_prompt_path,
    )
    app.state.tts = EdgeTTSService(settings.tts)
    app.state.busy = threading.Lock()  # v1: one active session at a time
    yield
    app.state.asr.close()


app = FastAPI(lifespan=lifespan)



class Session:
    """One WebSocket connection.

    ASR, Brain and TTS are blocking (sync) code, so the whole pipeline runs on its own
    thread. The WebSocket handler (async) only moves data in and out. If the pipeline
    ran inside the handler, it would block the event loop and the connection would stop.
    """

    def __init__(self, ws: WebSocket, loop: asyncio.AbstractEventLoop, asr, brain, tts):
        self.ws, self.loop = ws, loop
        self.asr, self.brain, self.tts = asr, brain, tts

        self.source = QueueSource()
        self.asr.source = self.source  # the ASR now reads this connection's audio

        self.voice = settings.tts.voice_id
        self.history: list[ConversationMessage] = []
        self.playback_done = threading.Event()
        self.thread = threading.Thread(target=self._run, daemon=True)

    # ---- called from the event loop (async side) ----

    def on_audio(self, data: bytes) -> None:
        self.source.push(data)

    def on_control(self, msg: dict) -> None:
        kind = msg.get("type")
        if kind == "config":
            if msg.get("voice"):
                self.voice = msg["voice"]
            self.brain.set_user_contacts(
                email=msg.get("email"),
                telegram_chat_id=msg.get("telegram"),
            )
        elif kind == "new_session":
            self.brain.reset_session()
            self.history.clear()
        elif kind == "playback_done":
            self.playback_done.set()

    # ---- called from the pipeline thread ----

    def _send(self, coro) -> None:
        # .result() makes the thread wait, so messages go out in order
        asyncio.run_coroutine_threadsafe(coro, self.loop).result(timeout=10)

    def _send_json(self, data: dict) -> None:
        self._send(self.ws.send_text(json.dumps(data, ensure_ascii=False)))

    def _send_audio(self, wav: bytes) -> None:
        self._send(self.ws.send_bytes(wav))

    def _run(self) -> None:
        try:
            while True:
                self._send_json({"type": "status", "state": "listening"})

                final = None
                for resp in self.asr.listen_stream():  # blocks until the user finishes
                    self._send_json({"type": "transcript", "text": resp.text, "final": resp.is_final})
                    final = resp
                if final is None or not final.text:
                    continue

                self._send_json({"type": "status", "state": "thinking"})
                try:
                    reply = self._answer(final.text)
                except (ConnectionError, EOFError):
                    raise
                except Exception:
                    log.exception("turn failed")
                    self._send_json({"type": "error", "message": "turn failed"})
                    reply = ""
                self._remember(final.text, reply)

                # Wait until the client has played everything. The server sends audio faster than
                # real time, so without this wait the ASR would listen while the agent is still speaking.
                self.playback_done.clear()
                self._send_json({"type": "turn_end"})
                self.playback_done.wait(timeout=60)
        except (ConnectionError, EOFError):
            log.info("session closed")
        except Exception:
            log.exception("session failed")

    def _answer(self, user_text: str) -> str:
        def emit(sentence: str, audio) -> None:
            self._send_json({"type": "reply", "text": sentence})
            self._send_audio(audio.audio)

        return run_turn(self.brain, self.tts, user_text, self.history, self.voice, emit)

    def _remember(self, user_text: str, reply: str) -> None:
        self.history = remember(self.history, user_text, reply, settings.brain.max_history)


@app.websocket("/ws")
async def ws_endpoint(ws: WebSocket):
    await ws.accept()
    state = ws.app.state

    if not state.busy.acquire(blocking=False):
        await ws.close(code=1013, reason="server busy")  # 1013 = try again later
        return

    session = Session(ws, asyncio.get_running_loop(), state.asr, state.brain, state.tts)
    session.thread.start()
    try:
        while True:
            msg = await ws.receive()
            if msg["type"] == "websocket.disconnect":
                break
            if msg.get("bytes") is not None:
                session.on_audio(msg["bytes"])
            elif msg.get("text") is not None:
                try:
                    session.on_control(json.loads(msg["text"]))
                except json.JSONDecodeError:
                    log.warning("bad control message")
    finally:
        session.source.close()  # makes asr.listen_stream() raise, so the thread can end
        session.playback_done.set()  # wakes the thread if it waits for the client
        # Wait for the thread. If we released the lock earlier, a new session could take the ASR
        # while this thread still uses it.
        await asyncio.to_thread(session.thread.join)
        state.busy.release()



STATIC_DIR = Path(__file__).parent / "static"
app.mount("/", StaticFiles(directory=STATIC_DIR, html=True), name="static")