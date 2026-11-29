# Latency Report

**Status: partial.** ASR timings exist (from `src/asr/report.md`). Brain, TTS and end-to-end timings are
**not recorded yet**, so those cells are marked TBD. Do not quote an end-to-end number until the benchmark in
[section 6](#6-benchmark-plan) has been run.

## 1. Requirement

The project brief sets a critical target of **less than 3 seconds from the end of the user's speech to the start of the
voice response**, under normal conditions, for turns without tools. Teams must measure and report the real latency.
A tool call (web search, email, Telegram) needs a second LLM round trip and is outside this target.

```text
user stops talking ──► silence wait ──► ASR ──► Brain first sentence ──► TTS first audio ──► playback starts
  t = 0                                                                                        t_end
                                  latency = t_end − t = silence wait + ASR + Brain + TTS
```

## 2. Where timing is logged today

| Stage | Code | Output |
|---|---|---|
| End-of-speech wait | `ASRConfig.silence_ms` (default 600 ms) | A setting, not a measurement |
| ASR | `src/asr/report.md` (manual benchmark) | Table, see section 3 |
| Brain first token | `LLM.stream_response` | Prints `[llm] first token: X.XXs` |
| TTS | `EdgeTTSService.synthesize` | Prints `[TTS \| voice] 'text' -> X ms` |
| End to end | `run_voice_loop` in `src/main.py` | Prints `[Latency] End-of-Speech -> First Audio: X.XXs` |

## 3. ASR results (measured)

Source: `src/asr/report.md`, two recorded clips (`Recording.m4a`, `Recording2.m4a`). Times are in seconds.
"Lowest" is the fastest run in the file. "Highest" is the slowest run for the same model and clip.

| Model | Clip | Lowest | Highest |
|---|---|---|---|
| omarxadel/hubert-large-arabic-egyptian | Recording | 0.49 | 5.33 |
| omarxadel/hubert-large-arabic-egyptian | Recording2 | 0.43 | 5.18 |
| faster-whisper large-v3-turbo | Recording | 2.11 | 468.04 |
| faster-whisper small | Recording | 2.34 | 2.34 (one run) |
| faster-whisper small | Recording2 | 3.61 | 3.61 (one run) |
| Qwen/Qwen3-ASR-0.6B | Recording | 2.88 | 19.33 |
| Qwen/Qwen3-ASR-0.6B | Recording2 | 493.31 | 493.31 (one run) |

How to read this: the runs for one model drop sharply after the first one (for example 468 s, 6.58 s, then about 2.1 s).
This suggests that early runs include model download, loading or warm-up, but **the report does not say so**.
Treat the lowest run as the steady-state figure only after confirming that.

**Missing from the ASR report (add these before the final report):**
the hardware used (GPU model), the length of each clip, the number of runs per model, reference transcripts,
and the word error rate (WER). Without reference transcripts, accuracy cannot be compared. Speed alone should not
decide the model, because the outputs differ between models (for example `المواعيد` / `الموعد` / `اوعيد` on the same clip).

## 4. What the 3-second budget allows (arithmetic, not a measurement)

Using the default `silence_ms = 600` and the lowest ASR time above, this is what is left for the Brain and TTS together:

| ASR model | ASR (s) | Silence (s) | Left for Brain + TTS (s) |
|---|---|---|---|
| HuBERT (Egyptian) | 0.43 to 0.49 | 0.6 | about 1.9 to 2.0 |
| Whisper large-v3-turbo | 2.11 | 0.6 | about 0.3 |
| Whisper small | 2.34 (Recording), 3.61 (Recording2) | 0.6 | about 0.06 on Recording, **negative** on Recording2 |
| Qwen3-ASR-0.6B | 2.88 | 0.6 | **negative** |

This assumes ASR runs only after the silence is detected (no streaming) and that real turns are about as long as the test clips.
If those hold, **only HuBERT leaves a realistic margin**. Whisper large-v3-turbo leaves about 0.3 s, which is unlikely
to be enough for an LLM round trip plus a network TTS call. Whisper small on Recording2 and Qwen already exceed the
budget on their own. Options to test: a faster or hosted ASR, streaming ASR, a shorter `silence_ms`,
or a GPU configuration that is faster than the one used for the report.

## 5. Brain and TTS (not yet measured)

| Stage | What to expect from the design | Measured |
|---|---|---|
| Brain first token | One streaming call to `gpt-5.4-mini`. System prompt is about 1,100 characters and history is capped at 10 messages | TBD |
| Brain first sentence | The TTS can only start when the splitter has a full sentence (8 or more characters ending in `. ! ? ؟ ،` or a newline). So the time depends on first token plus the length of the first clause | TBD |
| TTS first audio | `synthesize()` is blocking: it downloads the whole MP3 for the sentence from edge-tts, decodes it, then returns. Time grows with sentence length and needs internet | TBD |
| Tool turns | An extra LLM round trip plus the tool call itself. A filler sentence (`تمام، لحظة واحدة.`) is yielded first when the model says nothing before calling the tool | TBD, outside the 3 s target |

## 6. Benchmark plan

### 6.1 Fix the end-of-speech clock first

In `run_voice_loop`, the timer starts **after** `asr.listen()` returns, and `listen()` already includes the silence wait
and the transcription. So the printed `[Latency]` value covers only Brain + TTS, and it can print `PASS (<3s)` while the real
latency from the user's point of view is much higher. Two ways to fix this:

1. Have the ASR report when it decided that speech ended (for example a timestamp on `ASRResponse`) and start the clock there.
   This changes a shared interface, so all three developers must agree.
2. For the benchmark only, feed recorded WAV clips to `transcribe()`, start the clock when the clip ends, and add the
   configured `silence_ms` to the result.

### 6.2 What to record per run

| Column | Meaning |
|---|---|
| `run_id`, `utterance_id` | Which test sentence and which repetition |
| `voice` | `male` or `female` |
| `asr_model` | Model used |
| `silence_ms` | Configured end-of-speech wait |
| `asr_ms` | Transcription time |
| `brain_first_token_ms` | From sending the request to the first text |
| `brain_first_sentence_ms` | Until the splitter releases the first sentence |
| `tts_first_audio_ms` | `synthesize()` time for the first sentence |
| `e2e_ms` | `silence_ms + asr_ms + brain_first_sentence_ms + tts_first_audio_ms` |
| `used_tool` | `true` or `false` (report these separately) |
| `pass_3s` | `e2e_ms < 3000` |

### 6.3 Test set

30 to 50 spoken or recorded sentences: MSA and Egyptian Arabic, FAQ questions, follow-up questions, complaints,
and a few tool requests. Discard the first run of each model (warm-up) and say so. Run each sentence 3 to 5 times.
Report the **mean, median, 95th percentile and worst case**, and the **pass rate** against 3 s, in the table below.
Also write down the machine, GPU, network, and the exact model names.

### 6.4 Results (fill in after the benchmark)

| Configuration | Mean | Median | P95 | Worst | Pass rate (<3 s) |
|---|---|---|---|---|---|
| ASR: TBD, no tool | TBD | TBD | TBD | TBD | TBD |
| ASR: TBD, with tool (reported separately) | TBD | TBD | TBD | TBD | n/a |

## 7. Ideas to test (hypotheses, not results)

- Choose the ASR with the best speed and accuracy trade-off, and measure WER to justify it.
- Lower `silence_ms` and check how often it cuts the user off.
- Keep replies short (`max_tokens`, the 1 to 3 sentence rule in the prompt) so the first sentence arrives early.
- Pre-synthesize fixed phrases such as the filler sentence and greeting, so they play with no TTS delay.
- Reuse the TTS connection and start the first sentence sooner (the splitter already cuts at `،`).
- Make the server stream audio chunks to the browser as soon as each sentence is ready.
