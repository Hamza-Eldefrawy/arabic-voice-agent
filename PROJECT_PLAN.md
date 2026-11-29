<!-- Original team plan and task list, kept for reference.
     The project README is ../README.md -->

# Arabic AI Voice Agent
 
A voice-based Arabic customer service agent. The user speaks, the agent understands, thinks, and answers with voice.
 
```text
mic → ASR → Brain (LLM) → sentence splitter → TTS → speaker
```
 
**Goal of v1:** one working end-to-end pipeline. Enhancements come after it works.
**Target:** under 3 seconds from end of user speech to start of the agent's voice (for turns without tools).
 
## v1 Scope
 
| In scope | Postponed |
|---|---|
| Synchronous, one turn at a time | Interruption / barge-in |
| ASR owns mic, VAD, end-of-speech | Separate turn detection |
| Streaming text from Brain, sentence by sentence to TTS | WebRTC |
| Short-term memory (history list in `main.py`) | Async, events, long-term memory, metrics framework |
| Male and female voice | Knowledge base / reranking |
 
## Repository Structure
 
```text
src/
├── config.py           # global settings, one section per module
├── interfaces/
│   ├── types.py        # shared Pydantic schemas
│   ├── asr.py          # ASR abstract class
│   ├── brain.py        # Brain abstract class
│   └── tts.py          # TTS abstract class
├── asr/                # Dev 1
├── brain/              # Dev 2
├── tts/                # Dev 3
├── prompts/
│   └── system_ar.txt   # Arabic system prompt (not hardcoded)
└── main.py             # loop, sentence splitter, play()
.env                    # secrets (gitignored)
.env.example            # committed, keys without values
```
 
## Shared Contracts
 
All modules code against `src/interfaces/`. **Do not redefine these elsewhere.** Changes need a quick review from all three developers.
 
```python
ASR.listen()                         -> ASRResponse            # blocks until one utterance is done
ASR.transcribe(ASRRequest)           -> ASRResponse            # bytes in, text out (tests / benchmarks)
Brain.respond(BrainRequest)          -> Iterator[BrainChunk]   # streamed text pieces
TTS.synthesize(TTSRequest)           -> TTSResponse            # one sentence in, complete audio out
```
 
Audio contract: WAV bytes (the header carries the sample rate). Input to ASR is mono 16 kHz. `TTSResponse.sample_rate` is always set.
 
## Rules for Everyone
 
1. Modules never read `.env` or `os.environ`. They receive their config section through the constructor.
2. Config classes live in `config.py`. Add a field only when a module actually needs it.
3. Every module ships a **mock** implementation (ASR returns a fixed string, Brain yields two canned sentences, TTS returns a short beep) so `main.py` runs end to end from day one.
4. Do not touch another module's internals. Use the interfaces.
5. Changing `interfaces/`, `config.py` shared fields, or `main.py` needs all three devs to agree.
6. Log the latency of your module's main call (use `time.perf_counter()`).
---
 
## Task List
 
### Integration (all devs, first)
 
- [ ] create any needed function to the interface and ask for implementaiton
### Module 1: ASR (Dev 1) `src/asr/`
 
Responsibility: turn the user's speech into Arabic text. Owns the microphone, VAD, and end-of-speech detection.
 
**Tasks**
- [ ] `MockASR`: returns a fixed Arabic string
- [ ] Capture microphone audio (16 kHz, mono)
- [ ] Add VAD (e.g. Silero) to detect speech start and end
- [ ] Wait for silence (`silence_ms`, config, start at about 600) then stop the utterance
- [ ] Cap utterance length (`max_utterance_s`, about 15 s)
- [ ] Implement `transcribe(ASRRequest)` with the chosen model
- [ ] Implement `listen()`: record one utterance, call `transcribe`, return `ASRResponse`
- [ ] Return empty text for silence or noise
- [ ] Benchmark 2-3 models (Whisper variants, Qwen3-ASR) on real Egyptian Arabic clips, report WER and latency
- [ ] Log ASR latency
**Done when**
- Speaking one Arabic sentence returns correct text, and silence returns `""`
- `transcribe()` works on saved WAV files without a mic
- A long utterance does not crash
**Known limitations**
- Whisper-style models transcribe after the utterance ends, so latency adds to the silence wait
- Egyptian dialect accuracy varies a lot between models
- Names, emails, and numbers are the most error-prone
- Silence threshold trades speed against cutting the user off
### Module 2: Brain (Dev 2) `src/brain/`
 
Responsibility: understand the request and generate the reply. One LLM with function calling. Tools stay inside this module for now.
 
**Tasks**
- [ ] `MockBrain`: yields two canned Arabic sentences
- [ ] Write the Arabic system prompt in `prompts/system_ar.txt`: short sentences, no markdown, no lists, no emoji, 1 to 3 sentences per reply
- [ ] Build the prompt from system prompt + last `max_history` messages + user message
- [ ] Stream from the LLM and yield `BrainChunk` text pieces incrementally
- [ ] Add function calling and the internal tool loop (call tool, feed result back, continue streaming)
- [ ] Yield a short filler sentence (e.g. "تمام، لحظة") before a tool runs
- [ ] Tools, one at a time: Web Search, Telegram, Email (each with a timeout and structured result)
- [ ] Require confirmation before sending Email or Telegram messages
- [ ] Handle LLM and tool failures with a short spoken fallback, never a crash
- [ ] Log time to first token
**Done when**
- Text arrives incrementally, not as one block
- Replies are short, Arabic, and free of markdown
- A tool request works end to end and a tool failure produces a sensible message
**Known limitations**
- Time to first token dominates latency, so use a fast model and short history
- A tool call costs a second LLM round trip, so the 3-second target applies to non-tool turns
- Sent emails and messages cannot be undone
### Module 3: TTS (Dev 3) `src/tts/`
 
Responsibility: turn one sentence of text into natural Arabic audio.
 
**Tasks**
- [ ] `MockTTS`: returns a short beep as WAV
- [ ] Implement `synthesize(TTSRequest)` with the chosen engine (Azure, ElevenLabs, XTTS, or other)
- [ ] Support one male and one female voice through `voice_id`
- [ ] Return a consistent, always-set `sample_rate`
- [ ] Add text normalization before synthesis (numbers, abbreviations, mixed Arabic/English)
- [ ] Test with real Brain outputs, including Egyptian-dialect text
- [ ] Compare 2-3 engines on quality and time to audio
- [ ] Log time to audio
**Done when**
- A sentence becomes clear Arabic audio in both voices
- First-sentence latency is acceptable, and no empty audio is returned
**Known limitations**
- Arabic TTS quality is best on well-formed MSA, and dialect text can sound unnatural
- Very short chunks sound choppy, long ones add latency
- v1 is synchronous, so audio plays sentence by sentence with small gaps
### `main.py` (owner: Dev 3, reviewed by all)
 
- [ ] Sentence splitter: group Brain text pieces into sentences (split on `. ! ? ؟ ، \n`)
- [ ] `play()` for WAV bytes (e.g. `sounddevice`)
- [ ] Main loop: `listen` → `respond` → split → `synthesize` → `play` → update history
- [ ] Keep only the last N messages in history
- [ ] Load config and pass each module its own section
- [ ] Measure and print end-to-end latency (end of speech to first audio)
---
 
## Main Loop
 
```python
resp = asr.listen()
if not resp.text:
    continue
req = BrainRequest(user_message=resp.text, conversation_history=history)
for sentence in sentences(c.text for c in brain.respond(req)):
    play(tts.synthesize(TTSRequest(text=sentence, voice_id=voice)))
# then append the user message and the full reply to history
```
 
## Milestones
 
1. **All mocks run end to end** (end of week 1)
2. **Real ASR + mock Brain + mock TTS**, then Brain, then TTS, swapped one at a time
3. **Full pipeline with real modules**, measure latency
4. **Tools** (Web Search, then Telegram and Email with confirmation)
5. **Enhancements** once the pipeline is stable: interruption, turn detection, async playback, WebRTC
## Later (not in v1)
 
- Interruption and barge-in with echo handling
- Streaming ASR and smarter turn detection
- Background playback thread to remove gaps between sentences
- WebRTC transport
- Long-term memory and knowledge base
- Events and a metrics collector
 