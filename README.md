# Live Speech + AI Mock Interviewer

A fully voice-driven AI on your Mac: talk out loud, get spoken answers — plus a
voice **mock interviewer** for staff-level backend / distributed-systems
interviews, with rubric-based scoring.

Two interchangeable LLM backends:

- **Local (default, private):** Gemma 4 via [Ollama](https://ollama.com) —
  nothing leaves your machine.
- **Cloud (optional, free tier):** OpenAI's GPT-OSS 120B via
  [Groq](https://console.groq.com) — much faster and stronger, with automatic
  fallback to the local model if the free-tier rate limit is hit.

Speech in: [faster-whisper](https://github.com/SYSTRAN/faster-whisper).
Speech out: [Kokoro TTS](https://github.com/hexgrad/kokoro) (macOS `say` as
automatic fallback). Every LLM call is traced locally to JSONL, and can also
be sent to LangSmith or Langfuse.

```
Mic ──> VAD / push-to-talk ──> faster-whisper ──> LLM (Ollama local ─or─ Groq cloud)
                                                              │
Speaker <── Kokoro TTS (or macOS `say`) <────── short spoken reply
```

---

## Features

- **Voice chat** with three turn modes: hands-free (silence detection),
  push-to-talk, and fully manual (Enter starts *and* ends your turn).
- **Mock interviewer**: draws questions from a 17-question bank (distributed
  system design + core concepts), asks a generated follow-up per answer,
  scores against a per-question rubric in JSON mode, and writes a transcript
  + final scorecard. Selection is weighted toward topics you haven't been
  asked and topics where you scored low (persistent history).
- **Cloud offload with graceful degradation**: any Groq failure (429 rate
  limit, 403, 5xx, network) falls back to the local model for that call —
  a session never dies mid-interview.
- **Tracing done right**: local JSONL trace per session (exact messages
  sent, raw vs spoken reply, token counts, per-stage timings), optional
  LangSmith / Langfuse export. Trace events record the model that *actually*
  answered each call, including fallbacks.
- **Big-context behaviour on Groq** (128K): follow-ups see your earlier
  answers verbatim and can probe contradictions; the scorecard is written
  from the full transcript; chat keeps full history. On the local model the
  apps automatically use compact summaries sized for its 4096-token context.

## Requirements

- macOS on Apple Silicon (developed/tested on a MacBook Pro M1 Pro, 16 GB).
- [Homebrew](https://brew.sh) (the setup script installs the rest).
- For the local backend: [Ollama](https://ollama.com) with the model pulled:
  `ollama pull gemma4:latest` (≈9.6 GB).
- For the cloud backend (optional): a free Groq API key from
  <https://console.groq.com> — no credit card.
- Python 3.12 is installed automatically by the setup script if missing
  (Kokoro requires Python ≥3.10, <3.13).

## Installation

```bash
git clone https://github.com/utk1801/live-speech-gemma4.git
cd live-speech-gemma4
bash run.sh            # one-time setup for this folder, then launches the demo
```

`run.sh` will: select/install Python 3.12, install PortAudio, create `.venv`,
install the core dependencies (and try Kokoro once), verify the Ollama model
is present, start Ollama detached if it isn't running, and launch the demo.
Grant microphone access to your terminal when macOS asks — that's the most
common first-run blocker.

Manual equivalent:

```bash
brew install portaudio python@3.12
$(brew --prefix python@3.12)/bin/python3.12 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/pip install -r requirements-kokoro.txt   # optional, nicer TTS
.venv/bin/pip install -r requirements-tracing.txt  # optional, LangSmith/Langfuse
ollama serve        # or just open the Ollama app
```

After the one-time setup, day-to-day you only need the launchers — they call
`.venv/bin/python` directly, start Ollama if needed, and never reinstall
anything:

```bash
bash talk.sh        # voice chat
bash interview.sh   # mock interview
```

## Configuration & secrets

All keys live in **one file**, `tracing.env`, in the project folder. It is
loaded automatically at startup (real environment variables override it) and
is **git-ignored — never commit it**.

```bash
cp tracing.env.example tracing.env
chmod 600 tracing.env   # it contains secret keys
```

Fill in only what you use:

| Variable | Used for |
|---|---|
| `GROQ_API_KEY` | Cloud LLM backend (`--llm groq`) |
| `LANGSMITH_TRACING`, `LANGSMITH_API_KEY`, `LANGSMITH_PROJECT` | LangSmith tracing |
| `LANGFUSE_PUBLIC_KEY`, `LANGFUSE_SECRET_KEY`, `LANGFUSE_HOST` | Langfuse tracing (takes precedence over LangSmith if both are set) |

No keys at all is a fully supported configuration: local model + local JSONL
traces only.

## Usage — voice chat

```bash
bash talk.sh                       # hands-free: talk, pause to end your turn
bash talk.sh --mode ptt            # press Enter, talk, pause to finish
bash talk.sh --mode manual         # press Enter to START, Enter again to END the turn
bash talk.sh --text                # type instead of talking (pipeline test)
bash talk.sh --llm groq            # cloud model instead of local
bash talk.sh --voice am_michael    # pick a Kokoro voice (see below)
bash talk.sh --tts say --say-voice Daniel   # macOS voice instead of Kokoro
```

Say **"quit"** or press Ctrl+C to end. Each turn prints stage timings
(`[stt …] [llm …] [tts+play …]`) so you can see where latency goes.

**Kokoro voices** (`--voice`): US female `af_heart` (default), `af_bella`,
`af_nicole`, `af_sarah`, `af_sky`, `af_nova`; US male `am_michael`, `am_adam`,
`am_eric`, `am_liam`, `am_puck`; UK female `bf_emma`, `bf_isabella`, `bf_lily`;
UK male `bm_george`, `bm_lewis`, `bm_daniel`. New voices download
automatically on first use. macOS voices (`--say-voice`): `say -v '?'` lists
them (`Samantha` is the default).

## Usage — mock interviewer

```bash
bash interview.sh                              # 5 questions from the bank
bash interview.sh --mode manual                # recommended: think as long as you like mid-answer
bash interview.sh --llm groq --mode manual     # cloud model: deeper follow-ups, stricter scoring
bash interview.sh --questions 2                # quick test
bash interview.sh --questions 8                # longer session
bash interview.sh --fixed                      # benchmark: first 5 bank questions, in order
bash interview.sh --text                       # type answers (no mic)
```

How a question flows: the interviewer asks it aloud → you answer → it asks
**one follow-up generated from your answer** → you answer that → the answer
is **scored 1–5 against the question's rubric** (JSON mode) with spoken
feedback. At the end you get a spoken summary plus a written scorecard.

**Question bank (17):** *Design* — URL shortener, unique ID generator
(Snowflake), message queue, news feed fan-out, distributed key-value store,
file sync (Dropbox), multi-region authentication, agent identity platform.
*Concepts* — token bucket, distributed rate limiting, rate-limiting
algorithms compared, idempotency & retries, caching & invalidation,
passkeys/WebAuthn, JWT pitfalls, SCIM provisioning, secrets management.

Selection: weighted random — never-asked topics first, then your lowest
scores, at most 2 questions per area per session. History is kept in
`interviews/history.json` (git-ignored). Use `--fixed` when you want the
same 5 questions every time to compare scores across weeks.

**Outputs** (both git-ignored, they contain your voice transcripts):

- `interviews/interview_<timestamp>.md` — full transcript, scores, scorecard
- `interviews/history.json` — per-topic ask counts and last scores
- `traces/trace_interview_<timestamp>.jsonl` — every LLM call, traced

## Cloud backend — Groq (optional)

```bash
bash interview.sh --llm groq                            # GPT-OSS 120B (default)
bash interview.sh --llm groq --groq-model openai/gpt-oss-20b   # smaller/faster
```

Free-tier caps are per model (GPT-OSS 120B: 1,000 requests/day, 200K
tokens/day — roughly 7–10 full interviews or hundreds of chat turns).
GPT-OSS is a reasoning model, so the code pins `reasoning_effort: "low"`:
replies stay fast and its reasoning never leaks into spoken output.
Note: Groq retired its Llama model IDs for free/developer tiers in
Aug 2026; GPT-OSS 120B/20B are the current production models.

**Trade-off:** with `--llm groq`, prompts and transcripts go to Groq's
servers. With the default local backend, nothing leaves your Mac.

## Tracing

Local tracing is **on by default** in both apps (`--no-trace` to disable):
one JSONL file per session in `traces/`, one line per event
(`session_start`, `stt`, `llm`, `tts`, `error`, `session_end`). Each `llm`
line contains the exact `messages_sent`, the raw and spoken replies, the
model that actually answered, a `via_fallback` flag, and metrics
(input/output tokens, tokens/sec, load/prompt/generation/total ms,
`done_reason`).

```bash
tail -f traces/trace_*.jsonl      # watch live
cat traces/<file>.jsonl | jq .    # inspect afterwards
```

**LangSmith:** add the three `LANGSMITH_*` variables to `tracing.env`,
install `requirements-tracing.txt`, and run — startup prints
`LangSmith tracing ON`. Traces appear under your project in
<https://smith.langchain.com> (the free Developer plan's 5,000 traces/month
is far more than this project generates). **Langfuse** works the same way
via the `LANGFUSE_*` variables (cloud or self-hosted via `LANGFUSE_HOST`).
Cloud tracing sends prompts/transcripts to that provider; with no keys set,
nothing is sent even if the packages are installed.

## Project structure

```
voice_demo.py            # voice chat + all shared machinery (LLM backends,
                         #   tracing, TTS/STT, recording modes)
interview.py             # the mock interviewer + question bank
talk.sh / interview.sh   # daily launchers (self-healing, no activation needed)
run.sh                   # one-time setup for a fresh folder
requirements.txt         # core deps (Ollama calls use stdlib urllib — no requests)
requirements-kokoro.txt  # optional Kokoro TTS (Python <3.13)
requirements-tracing.txt # optional LangSmith + Langfuse SDKs
tracing.env.example      # template for all keys (copy to tracing.env)
```

Design notes worth knowing:

- All LLM calls funnel through one function, which is what makes the
  backend switch, the tracing, and the fallback simple and reliable.
- Local tuning (M1 Pro, 16 GB): `num_ctx` 4096 (Gemma 4 supports 128K, but
  the KV cache would starve Whisper/TTS/macOS), replies steered short by
  the system prompt with `num_predict` 512 as headroom, thinking disabled
  (`think: false` — hidden reasoning tokens otherwise eat the reply
  budget), `keep_alive: 10m` so the 9.6 GB model stays loaded between turns.
- The interviewer carries only structured per-question state
  (`{topic, score, summary}`) into later prompts on the local model —
  full answers would overflow 4096 tokens by question 3. On Groq it
  upgrades to verbatim context automatically.

## Troubleshooting

| Symptom | Cause / fix |
|---|---|
| `No matching distribution found for kokoro` | You're on Python 3.13+. Kokoro needs <3.13 — `bash run.sh` rebuilds the venv with Python 3.12. |
| `HTTP 403 … error code: 1010` from Groq | Cloudflare blocking a bot-like request signature. Already fixed in code (browser User-Agent) — if it persists, try with VPN off. |
| `HTTP 404 … model does not exist` from Groq | The model ID was retired (Groq rotates free-tier models). Check <https://console.groq.com/docs/models> and pass a current ID via `--groq-model`. |
| Empty Gemma reply, `[tts+play 0.0s]` | Thinking tokens eating the budget — fixed via `think: false`; make sure your `voice_demo.py` is current. |
| Demo runs under `run.sh` but not later | Stale shell state / wrong folder — always launch via `bash talk.sh` from the project folder; it uses the folder's own `.venv`. |
| Mic records silence | Grant microphone permission to your terminal app (System Settings → Privacy & Security → Microphone). |
| First turn is slow | Normal: model load + Whisper load. Later turns show the real timings. |
| It's laggy overall | Close Chrome/Cursor (RAM), try `--tts say`, or check `ollama ps` shows the model at 4096 context. |

## Privacy & security

- Default mode is fully local: audio is never saved (only its transcript),
  and traces stay on your machine.
- Secrets exist only in `tracing.env` (git-ignored, `chmod 600`). The
  committed `*.env.example` files contain placeholders only.
- Optional cloud features (Groq, LangSmith, Langfuse) each send data only
  when you explicitly configure them.

## License

MIT — see [LICENSE](LICENSE).
