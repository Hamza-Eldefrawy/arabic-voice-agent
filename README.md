# Arabic AI Voice Agent

An Arabic customer-service voice agent built for the Cellula Technologies NLP internship.
The user speaks, the agent understands (Modern Standard and Egyptian Arabic), thinks with an LLM,
can search the web and send email or Telegram messages **after spoken confirmation**,
and answers with a male or female voice.

**Main requirement:** under 3 seconds from the end of the user's speech to the start of the agent's voice.
See [docs/LATENCY_REPORT.md](docs/LATENCY_REPORT.md) for what has and has not been measured.

## Live Demo

- **Live Deployment:** https://arabic-voice-ai.vercel.app/

![Voice Agent UI - Start](docs/screenshot-1.png)
![Voice Agent UI - Active Session](docs/screenshot-2.png)

## Project status

| Component | State |
|---|---|
| Shared interfaces (`src/interfaces`) | Done |
| ASR: `FasterWhisperASR.transcribe()` | Implemented, 3 models compared (`src/asr/report.md`) |
| ASR: `listen()` (microphone + VAD) | **Not implemented** (raises `NotImplementedError`) |
| Brain: streaming, tool loop, Arabic system prompt | Implemented, unit-tested with mocks |
| Brain: confirmation before email / Telegram | Implemented (in memory), unit-tested with mocks, live test pending |
| TTS: edge-tts, male + female Egyptian voices, text normalizer | Implemented |
| Local voice loop (`src/main.py`) | Implemented, no start-up entry point yet |
| FastAPI + WebSocket server, web UI | **Not started** |
| End-to-end latency benchmark (CSV) | **Not done** |
| Dockerfile | Written, see [Docker](#docker) |

## Architecture

```text
 Microphone / browser
        │  WAV, mono, 16 kHz
        ▼
 ┌───────────────┐   text    ┌────────────────────────────┐  text chunks (streamed)
 │ ASR (Module 1)│ ────────► │ Brain (Module 2)           │ ─────────────────────┐
 │ VAD + Whisper │           │ LLM + tools + confirmation │                      │
 └───────────────┘           └────────────────────────────┘                      ▼
                                                                    ┌──────────────────────┐
 Speaker / browser  ◄── WAV ◄──── TTS (Module 3) ◄── sentence ◄──── │   Sentence splitter  │
                                  edge-tts, male/female             │  (in src/main.py)    │
                                                                    └──────────────────────┘
```

Every module codes against the abstract classes in `src/interfaces/` and never reads `.env` itself.

| Contract | Input → Output |
|---|---|
| `ASR.listen()` | blocks until one utterance is done → `ASRResponse(text)` |
| `ASR.transcribe(ASRRequest)` | WAV bytes → `ASRResponse` (used by tests and benchmarks) |
| `Brain.respond(BrainRequest)` | user text + history → stream of `BrainChunk(text)` |
| `TTS.synthesize(TTSRequest)` | one sentence + `voice_id` → `TTSResponse(audio, sample_rate)` |

### One conversation turn

1. `asr.listen()` returns the recognized text. Silence or noise returns an empty string, which is ignored.
2. `brain.respond()` streams text. `split_into_sentences()` cuts it at `. ! ? ؟ ،` or a newline (minimum 8 characters).
3. Each sentence goes to `tts.synthesize()` and is played immediately, so the first sentence is heard before the reply is finished.
4. `main.py` appends the user text and the full reply to a short history list (last 10 messages).

### Inside the Brain

```text
BrainRequest
   │
   ├─ pending email/Telegram action? ──yes──► user said yes → send it
   │                                          user said no  → cancel it
   │                                          anything else → ask again   (the LLM is not used)
   no
   ▼
PromptBuilder: system prompt + history + user message
   ▼
LLM.stream_response  (OpenAI Chat Completions, streaming)
   ├─ text delta ───────────────────────────► yielded as BrainChunk
   └─ tool call → run tool → feed result back → continue (max 3 rounds; the last round has no tools)
```

| File | Job |
|---|---|
| `brain/brain.py` | Confirmation logic, calls the LLM, wraps text in `BrainChunk`, spoken fallback on errors |
| `brain/llm.py` | OpenAI client, streaming, tool-call loop, filler sentence while a tool runs, first-token timing |
| `brain/prompt_builder.py` | Builds the message list from the system prompt file and the request |
| `brain/prompts/system_ar.txt` | Arabic system prompt: short spoken replies, no Markdown, honest about tools, escalate instead of guessing |
| `brain/tools/` | `web_search` (Tavily), `send_email` (SMTP), `send_telegram` (Bot API) |
| `brain/database/`, `brain/memory/` | PostgreSQL conversation storage. **Not used by the current Brain**, which gets history from `BrainRequest` |

**Safeguard for sending messages.** The LLM can only call `send_email` and `send_telegram` to *prepare* a message.
The prepared action is held by the Brain. It is sent only when the user's next message matches an approval phrase
(for example `أيوه ابعتها`, `موافق`, `yes`). The model cannot skip this step, because the check is plain code.
The email tool also rejects addresses that are not valid in form.

### TTS

`EdgeTTSService` uses edge-tts with `ar-EG-SalmaNeural` (`voice_id="female"`) and `ar-EG-ShakirNeural` (`"male"`).
It needs no API key but needs internet. The MP3 reply is decoded to PCM with `miniaudio` and returned as WAV.
`normalizer.py` removes Markdown characters and spells out symbols such as `%` and `@`.
`MockTTS` returns a short beep for testing without network.

## Repository structure

```text
.
├── Dockerfile
├── requirements.txt          # runtime dependencies (tested versions)
├── requirements-asr.txt      # optional local Whisper (GPU)
├── .env.example              # variable names only, no secrets
├── docs/
│   ├── LATENCY_REPORT.md
│   └── PROJECT_PLAN.md       # original team plan and task list
├── tests/                    # pytest unit tests (mocked) + optional DB integration tests
├── scripts/                  # manual smoke tests that call real services
└── src/
    ├── config.py             # Pydantic settings, one section per module
    ├── main.py               # sentence splitter, playback, voice loop, latency print
    ├── interfaces/           # shared schemas and abstract classes
    ├── asr/                  # speech recognition + model comparison report
    ├── brain/                # LLM, tools, confirmation, prompt (see above)
    └── tts/                  # edge-tts engine and text normalizer
```

## Setup (local)

Requires Python 3.12 (the test suite was run on 3.12).

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt pytest
cp .env.example .env             # then fill in your keys
pytest
```

`pytest` runs the unit tests with mocks, so it needs no API keys. The two database integration tests are skipped
unless `TEST_DATABASE_URL` points to a dedicated PostgreSQL test database.

Local speech recognition is optional and needs an NVIDIA GPU (`src/asr/whisper.py` uses `device="cuda"`):

```bash
pip install -r requirements-asr.txt
```

On Linux, `sounddevice` also needs the PortAudio library (`sudo apt install libportaudio2`).

### Environment variables

Copy `.env.example` to `.env`. **Never commit `.env`.** Write values without quotes.

| Variable | Used for |
|---|---|
| `OPENAI_API_KEY`, `OPENAI_MODEL`, `OPENAI_API_BASE` | Brain LLM (default model `gpt-5.4-mini`) |
| `TAVILY_API_KEY` | Web search tool |
| `TELEGRAM_BOT_TOKEN`, `TELEGRAM_CHAT_ID` | Telegram tool (messages go to this one chat) |
| `SMTP_HOST`, `SMTP_PORT`, `SMTP_USER`, `SMTP_PASSWORD`, `EMAIL_FROM` | Email tool. For Gmail, `SMTP_PASSWORD` must be an App Password |
| `DATABASE_URL` | Optional, conversation database layer only |
| `DEEPGRAM_API_KEY`, `HF_TOKEN`, `ELEVENLABS_API_KEY`, `AZURE_SPEECH_KEY`, `AZURE_SPEECH_REGION` | Listed by the ASR/TTS owners. Not read by `src/config.py` today |

Brain tuning lives in `BrainConfig` (`src/config.py`): `max_history=10`, `timeout=15` s, `max_tool_rounds=3`, `max_tokens=300`.
You can override them with `BRAIN__MAX_TOKENS=200` style variables.

## Docker

```bash
docker build -t arabic-voice-agent .
docker run --rm --env-file .env -p 8000:8000 arabic-voice-agent
```

- The image installs `requirements.txt`, copies only `src/`, and runs as a non-root user. Secrets are never baked in;
  pass them at run time with `--env-file` or `-e`.
- **The server does not exist yet.** The default command is `uvicorn src.server:app` (override with `APP_MODULE`),
  and it will start once `src/server.py` is written. Until then, check the image with:
  ```bash
  docker run --rm --env-file .env arabic-voice-agent \
    python -c "from src.brain.brain import Brain; print('ok')"
  ```
- A container has no microphone or speaker. The hosted version must receive audio from the browser over a WebSocket.
  `libportaudio2` is installed only because `src/main.py` imports `sounddevice`.
- Local Whisper is excluded by default (`--build-arg WITH_ASR=1` adds it). It also needs a CUDA base image and
  `docker run --gpus all`, and most free hosts have no GPU. Use a hosted ASR service or a CPU setting for deployment.
- `docker run --env-file` keeps quotes as part of the value, so write `OPENAI_MODEL=gpt-5.4-mini` without quotes.
  If keys are rejected inside the container, check that `.env` does not use Windows (CRLF) line endings.
- Platforms such as Render or Railway set `PORT` themselves. Check your host's documentation for its port setting.

## Latency

Target: under 3 s from end of speech to first audio, for turns without tools (a tool call costs a second LLM round trip).

| Stage | Where it is logged | Measured so far |
|---|---|---|
| End-of-speech wait | `ASRConfig.silence_ms = 600` | Setting only |
| ASR | `src/asr/report.md` | Yes, 3 models (lowest runs: about 0.4 s to 3.6 s) |
| Brain first token | `[llm] first token: …s` | Printed, not recorded |
| TTS first sentence | `[TTS …]` line, in ms | Printed, not recorded |
| End to end | `[Latency] … [PASS/SLOW]` in `main.py` | **Not reliable yet**, see the report |

Full details, the budget arithmetic and the measurement plan are in [docs/LATENCY_REPORT.md](docs/LATENCY_REPORT.md).

## Known limitations

- **One conversation per Brain.** The pending email/Telegram action is stored on the Brain and LLM objects, with no
  session id and no expiry. A multi-user server must create one Brain per session, or the confirmation state must be
  stored per session.
- **ASR is GPU-only today** (`device="cuda"`) and `listen()` is not implemented.
- **TTS needs internet.** `TTSConfig.engine` defaults to `"azure"`, but only edge-tts is implemented.
- **Email and Telegram sending has been tested with mocks only.** A live test with real keys is still to do.
- **The conversation database is not connected to the Brain.** `src/brain/database/init_db.py` refers to an undefined
  `config`, and the scripts in `scripts/` were written for the earlier database-backed Brain.
- Latency has not been validated end to end.

## Roadmap

See [docs/PROJECT_PLAN.md](docs/PROJECT_PLAN.md) for the original plan. Next steps:
the end-to-end benchmark CSV, the FastAPI + WebSocket server with the male/female selector and live latency display,
FAQ grounding with human escalation, live email and Telegram tests, and the LaTeX report.


## OpenAI ASR & Deployment

### ASR Provider Configuration
Set the ASR engine in `.env` (or environment variables):

```env
OPENAI_API_KEY=your_openai_api_key
ASR__ENGINE=openai
ASR__OPENAI_MODEL=gpt-4o-mini-transcribe
ASR__LANGUAGE=ar
```

- `ASR__ENGINE`: `"openai"` (API-based, recommended for cloud/CPU), `"whisper"` (local Faster-Whisper), or `"hubert"` (local HuggingFace HuBERT).
- `ASR__OPENAI_MODEL`: Defaults to `gpt-4o-mini-transcribe` (supports Modern Standard and Egyptian Arabic).

### Running Locally
```bash
uvicorn src.server:app --host 0.0.0.0 --port 8000
```

### Deploying on Vercel
- Set `OPENAI_API_KEY` and `ASR__ENGINE=openai` in Vercel Environment Variables.
- `requirements.txt` contains only lightweight production dependencies (no PyTorch, CUDA, or Faster-Whisper).
- **Note on WebSockets & Streaming:** `OpenAIASR` performs **utterance-level transcription** (collects one complete utterance via energy-based endpointing, converts PCM16 to WAV in-memory, and emits a single `is_final=True` response) rather than true streaming partials. Also, `src/server.py` uses WebSockets (`/ws`), so the FastAPI backend should be hosted on a WebSocket-capable container/host (e.g. Railway/Fly.io/Render) if you deploy the static UI on Vercel.
