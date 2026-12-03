#!/usr/bin/env python3
"""
Live speech demo tuned for gemma4:latest on a 16GB M1 Pro MacBook Pro.

Pipeline:  Mic -> (silence VAD) -> faster-whisper base.en -> Ollama gemma4:latest
           -> Kokoro TTS (fallback: macOS `say`) -> Speaker

Tuning for 16GB unified memory:
  - Ollama num_ctx = 4096 (not the model's 128K) to keep KV cache ~small
  - num_predict = 140 and a system prompt that forces 1-3 short spoken sentences
  - Whisper base.en (~150MB) instead of small.en, int8 on CPU
  - History trimmed to the last 6 turns
  - TTS speaks sentence-by-sentence, so first audio starts before the
    full reply has been synthesised

Modes:
  vad  (default)  hands-free: just start talking, it stops on silence
  ptt             press Enter, talk, it stops on silence

Test without a mic:  python3 voice_demo.py --text
"""
import argparse
import datetime
import json
import os
import re
import subprocess
import sys
import time
import urllib.request

OLLAMA_URL = "http://127.0.0.1:11434/api/chat"
MODEL = "gemma4:latest"
SAMPLE_RATE = 16000

SYSTEM_PROMPT = (
    "You are a friendly voice assistant in a live spoken conversation. "
    "Reply in 1 to 3 short, plain sentences. Speak naturally, like a person. "
    "No markdown, no bullet points, no code, no emojis, no lists. "
    "If you don't know something, say so briefly."
)


# ---------------------------------------------------------------- tracing
class TraceLog:
    """One JSONL file per session: traces/trace_<timestamp>.jsonl

    Each line is one event (session_start, stt, llm, tts, error) with the
    full prompt sent to Ollama, the reply, Ollama's own token/timing
    metrics, and wall-clock stage timings. Inspect with:
        cat traces/trace_*.jsonl | python3 -m json.tool --json-lines
    or simply:  tail -f traces/trace_<...>.jsonl  in a second terminal.
    """

    def __init__(self, enabled=True, app="voice_demo"):
        self.enabled = enabled
        self.path = None
        if enabled:
            base = os.path.join(os.path.dirname(os.path.abspath(__file__)), "traces")
            os.makedirs(base, exist_ok=True)
            stamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
            self.path = os.path.join(base, f"trace_{app}_{stamp}.jsonl")
            print(f"Tracing LLM interactions to: {self.path}")

    def log(self, event, **fields):
        if not self.enabled:
            return
        rec = {"ts": datetime.datetime.now().isoformat(timespec="milliseconds"),
               "event": event, **fields}
        try:
            with open(self.path, "a") as f:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        except Exception:
            pass  # tracing must never break the demo


def ollama_metrics(data):
    """Pull Ollama's own numbers out of a /api/chat response (durations are ns)."""
    def ms(ns):
        return round(ns / 1e6, 1) if isinstance(ns, (int, float)) else None
    ev, evd = data.get("eval_count"), data.get("eval_duration")
    return {
        "done_reason": data.get("done_reason"),
        "prompt_tokens": data.get("prompt_eval_count"),
        "reply_tokens": ev,
        "tokens_per_sec": round(ev / (evd / 1e9), 1) if ev and evd else None,
        "load_ms": ms(data.get("load_duration")),
        "prompt_eval_ms": ms(data.get("prompt_eval_duration")),
        "eval_ms": ms(evd),
        "total_ms": ms(data.get("total_duration")),
    }


# ---------------------------------------------------------------- mic / VAD
def record_until_silence(threshold=0.012, silence_s=0.9, max_s=20.0, min_s=0.4):
    """Record from the default mic until `silence_s` of quiet after speech."""
    try:
        import numpy as np
        import sounddevice as sd
    except ImportError:
        sys.exit(
            "sounddevice/numpy not installed in the Python running this script "
            f"({sys.executable}). Use the launcher:  bash talk.sh --mode ptt"
        )

    print("🎙️  Listening... (start talking, pause to finish)")
    chunks, silent_for, heard_speech, elapsed = [], 0.0, False, 0.0
    block = int(SAMPLE_RATE * 0.1)  # 100ms blocks
    with sd.InputStream(samplerate=SAMPLE_RATE, channels=1, dtype="float32") as stream:
        while elapsed < max_s:
            data, _ = stream.read(block)
            chunks.append(data.copy())
            elapsed += 0.1
            level = float(np.abs(data).mean())
            if level >= threshold:
                heard_speech, silent_for = True, 0.0
            elif heard_speech:
                silent_for += 0.1
                if silent_for >= silence_s:
                    break
    audio = np.concatenate(chunks).flatten() if chunks else None
    if not heard_speech or audio is None or len(audio) < SAMPLE_RATE * min_s:
        return None
    return audio


def record_manual():
    """Fully manual push-to-talk: Enter STARTS recording, Enter ENDS it.

    No silence detection at all — the turn is exactly what happens between
    the two keypresses. Built for the live interview: a thinking pause
    mid-answer must not end the turn (the VAD/ptt modes stop on ~0.9s of
    quiet). Returns the audio array, or None if almost nothing was said.
    """
    try:
        import numpy as np
        import sounddevice as sd
    except ImportError:
        sys.exit(
            "sounddevice/numpy not installed in the Python running this script "
            f"({sys.executable}). Use the launcher:  bash talk.sh"
        )
    frames = []

    def _cb(indata, nframes, time_info, status):
        frames.append(indata.copy())

    input("⏎  Press Enter to START your turn...")
    stream = sd.InputStream(samplerate=SAMPLE_RATE, channels=1,
                            dtype="float32", callback=_cb)
    t0 = time.time()
    with stream:
        input("🔴 Recording... press Enter to END your turn")
    if not frames:
        return None
    audio = np.concatenate(frames).flatten()
    if len(audio) < SAMPLE_RATE * 0.25:
        print("   (almost nothing recorded — turn skipped)")
        return None
    print(f"   [recorded {time.time() - t0:.1f}s]")
    return audio


# ---------------------------------------------------------------- STT
class Transcriber:
    def __init__(self, model_name="base.en", initial_prompt=None):
        try:
            from faster_whisper import WhisperModel
        except ImportError:
            sys.exit(
                "faster_whisper is not installed in the Python running this script "
                f"({sys.executable}).\n"
                "You are probably running system python3 instead of the venv.\n"
                "Fix: use the launcher —  bash talk.sh --mode ptt  — it always uses .venv/bin/python."
            )
        print(f"Loading Whisper {model_name} (first run downloads it if needed)...")
        # int8 on CPU is the reliable path on Apple Silicon for faster-whisper
        self.model = WhisperModel(model_name, device="cpu", compute_type="int8")
        # Optional domain vocabulary bias (used by interview.py for terms
        # like DPoP / RFC 8693 / ID-JAG). None = demo behaviour, unchanged.
        self.initial_prompt = initial_prompt

    def transcribe(self, audio) -> str:
        segments, _ = self.model.transcribe(
            audio, language="en", beam_size=1, vad_filter=True,
            vad_parameters=dict(min_silence_duration_ms=500),
            initial_prompt=self.initial_prompt,
        )
        return " ".join(s.text.strip() for s in segments).strip()


# ---------------------------------------------------------------- LLM
# Ollama is called with the standard library only (urllib) — deliberately
# no `requests` dependency, so `--text --tts say` works with zero pip
# installs and a missing/inactive venv can't break the LLM test stage.
def _post_json(url, payload, timeout=120, headers=None):
    hdrs = {"Content-Type": "application/json"}
    if headers:
        hdrs.update(headers)
    req = urllib.request.Request(url, data=json.dumps(payload).encode(), headers=hdrs)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return json.loads(resp.read())
    except urllib.error.HTTPError as e:
        try:
            body = e.read().decode(errors="replace")[:500]
        except Exception:
            body = ""
        raise RuntimeError(f"HTTP {e.code} from {url}: {body}") from e


def _get_json(url, timeout=5):
    with urllib.request.urlopen(url, timeout=timeout) as resp:
        return json.loads(resp.read())


def _load_local_env():
    """Load tracing.env (or .env) from the project folder, if present.

    Lets the user put Langfuse/LangSmith keys in a file once instead of
    exporting them in every terminal. Real environment variables win —
    file values only fill in keys that aren't already set. The file holds
    a secret key: keep it local, chmod 600, never share/commit it.
    """
    here = os.path.dirname(os.path.abspath(__file__))
    for name in ("tracing.env", ".env"):
        path = os.path.join(here, name)
        if not os.path.exists(path):
            continue
        try:
            for line in open(path):
                line = line.strip()
                if not line or line.startswith("#") or "=" not in line:
                    continue
                key, _, val = line.removeprefix("export ").partition("=")
                os.environ.setdefault(key.strip(), val.strip().strip("'\""))
        except Exception:
            pass
        break


_load_local_env()


# --- Optional cloud tracing: Langfuse (chosen 2026-12-02) or LangSmith ---
# Every Ollama call goes through _ollama_chat below. ONE external backend
# can be active, selected by environment at startup, in this order:
#   1. Langfuse  — LANGFUSE_PUBLIC_KEY + LANGFUSE_SECRET_KEY set
#                  (cloud, or self-hosted via LANGFUSE_HOST)
#   2. LangSmith — LANGSMITH_API_KEY + LANGSMITH_TRACING=true set
#   3. Neither   — local JSONL trace only (the default, fully private)
# The backend's decorator wraps the plain function — no LangChain needed.
# If keys are set but the package isn't installed, we warn at startup and
# fall back to JSONL instead of crashing.
TRACING_BACKEND = "local"
TRACING_PACKAGE_MISSING = False


def _tracer_for(run_name):
    """Tracing decorator for one LLM run name, using the selected backend."""
    global TRACING_BACKEND, TRACING_PACKAGE_MISSING
    if os.environ.get("LANGFUSE_PUBLIC_KEY") and os.environ.get("LANGFUSE_SECRET_KEY"):
        try:
            from langfuse import observe
            TRACING_BACKEND = "langfuse"
            return lambda fn: observe(fn, as_type="generation", name=run_name)
        except Exception:
            TRACING_PACKAGE_MISSING = True
    if os.environ.get("LANGSMITH_API_KEY"):
        try:
            from langsmith import traceable as _ls_traceable
            TRACING_BACKEND = "langsmith"
            return lambda fn: _ls_traceable(fn, run_type="llm", name=run_name)
        except Exception:
            TRACING_PACKAGE_MISSING = True
    return lambda fn: fn


GROQ_DEFAULT_MODEL = "openai/gpt-oss-120b"
_llm_traceable = _tracer_for(f"ollama/{MODEL}")
# NOTE: there is deliberately no static _groq_traceable. The Groq traced
# run name is built per call inside llm_chat from the *current* GROQ_MODEL,
# so a --groq-model override (or a future default change) can never leave
# traces stamped with a stale model name.
# Back-compat alias (interview.py previously imported this name)
LANGSMITH_AVAILABLE = TRACING_BACKEND in ("langfuse", "langsmith")


def flush_traces():
    """Langfuse buffers traces in the background — flush before exit so the
    last turns of a session aren't lost when the user quits / Ctrl+Cs."""
    if TRACING_BACKEND == "langfuse":
        try:
            from langfuse import get_client
            get_client().flush()
        except Exception:
            pass


@_llm_traceable
def _ollama_chat(payload, timeout=120):
    """The single Ollama /api/chat call used by both apps — cloud-traced."""
    return _post_json(OLLAMA_URL, payload, timeout=timeout)


# --- Optional cloud LLM backend: Groq (free tier), added 2026-12-02 ---
# --llm groq routes the SAME payloads to Groq's OpenAI-compatible API and
# translates the response back into Ollama's shape, so every caller (chat,
# interviewer, metrics, tracing) works unchanged. Default model is
# openai/gpt-oss-120b (Groq retired llama-3.3-70b-versatile and
# llama-3.1-8b-instant for free/developer tiers on 2026-08-16 and named
# gpt-oss-120b / gpt-oss-20b as the replacements). gpt-oss is a reasoning
# model, so we pin reasoning_effort=low — short replies stay snappy and
# JSON scoring stays reliable. Override with --groq-model.
# Key: GROQ_API_KEY in tracing.env (loaded above) or the environment.
# On a 429 (free-tier rate limit) the call falls back to local Ollama.
GROQ_URL = "https://api.groq.com/openai/v1/chat/completions"
LLM_BACKEND = "ollama"
GROQ_MODEL = GROQ_DEFAULT_MODEL


def configure_llm(backend="ollama", groq_model=None):
    """Select the LLM backend from CLI args. Returns the active backend."""
    global LLM_BACKEND, GROQ_MODEL
    if groq_model:
        GROQ_MODEL = groq_model
    LLM_BACKEND = backend
    if backend == "groq" and not os.environ.get("GROQ_API_KEY"):
        print("⚠️  --llm groq but GROQ_API_KEY is not set (add it to tracing.env) "
              "— using local Ollama instead")
        LLM_BACKEND = "ollama"
    return LLM_BACKEND


def llm_label():
    return f"groq/{GROQ_MODEL}" if LLM_BACKEND == "groq" else MODEL


def _groq_chat(payload, timeout=120):
    opts = payload.get("options", {})
    body = {
        "model": GROQ_MODEL,
        "messages": payload["messages"],
        "temperature": opts.get("temperature", 0.7),
        "max_tokens": opts.get("num_predict", 512),
        "stream": False,
    }
    if payload.get("format") == "json":
        body["response_format"] = {"type": "json_object"}
    if "gpt-oss" in GROQ_MODEL:
        body["reasoning_effort"] = "low"  # reasoning model: keep voice replies fast
    raw = _post_json(GROQ_URL, body, timeout=timeout,
                     headers={
                         "Authorization": f"Bearer {os.environ['GROQ_API_KEY']}",
                         # Cloudflare (error 1010) blocks Python-urllib's default
                         # signature at Groq's edge — send a browser UA instead.
                         "User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
                                       "AppleWebKit/537.36 (KHTML, like Gecko) "
                                       "Chrome/126.0 Safari/537.36",
                         "Accept": "application/json",
                     })
    choice = (raw.get("choices") or [{}])[0]
    usage = raw.get("usage") or {}

    def ns(seconds):
        return int((seconds or 0) * 1_000_000_000)

    return {
        "model": raw.get("model", GROQ_MODEL),
        "message": {"role": "assistant",
                    "content": (choice.get("message") or {}).get("content") or ""},
        "done": True,
        "done_reason": choice.get("finish_reason") or "stop",
        "prompt_eval_count": usage.get("prompt_tokens", 0),
        "eval_count": usage.get("completion_tokens", 0),
        "prompt_eval_duration": ns(usage.get("prompt_time")),
        "eval_duration": ns(usage.get("completion_time")),
        "load_duration": 0,
        "total_duration": ns(usage.get("total_time")),
    }


def llm_chat(payload, timeout=120):
    """The one LLM entry point both apps call — Groq if selected, else
    Ollama. Any Groq-side failure (429 rate limit, 403 edge block, 5xx,
    network) falls back to local Ollama for that call instead of crashing
    the session; the reason is printed so config problems stay visible."""
    if LLM_BACKEND == "groq":
        try:
            traced_groq = _tracer_for(f"groq/{GROQ_MODEL}")(_groq_chat)
            return traced_groq(payload, timeout=timeout)
        except (RuntimeError, urllib.error.URLError, TimeoutError, ConnectionError) as e:
            reason = str(e)
            if "429" in reason or "rate_limit" in reason.lower():
                print("   [Groq rate limit hit — falling back to local Gemma for this call]")
            else:
                print(f"   [Groq call failed ({reason[:160]}) — falling back to local Gemma for this call]")
            return _ollama_chat(payload, timeout=timeout)
    return _ollama_chat(payload, timeout=timeout)


def ask_ollama(history, user_text):
    messages = [{"role": "system", "content": SYSTEM_PROMPT}] + history + [
        {"role": "user", "content": user_text}
    ]
    data = llm_chat({
        "model": MODEL,
        "messages": messages,
        "stream": False,
        "think": False,               # no hidden reasoning tokens — they were
                                      # eating the whole token budget and
                                      # leaving message.content empty (fixed
                                      # 2026-12-02: reply printed blank, tts 0.0s)
        "keep_alive": "10m",          # keep gemma4 loaded between turns
        "options": {
            "num_ctx": 4096,          # <-- the key 16GB tuning knob
            "num_predict": 512,       # headroom only — reply *length* is
                                      # controlled by the system prompt, not
                                      # by starving the token budget
            "temperature": 0.7,
        },
    }, timeout=120)
    msg = data.get("message", {})
    content = (msg.get("content") or "").strip()
    if not content and msg.get("thinking"):
        # Fallback if a build still returns reasoning instead of content
        content = msg["thinking"].strip()
    if not content:
        print(f"   [debug] EMPTY reply from Ollama: done_reason={data.get('done_reason')} "
              f"eval_count={data.get('eval_count')} message_keys={list(msg.keys())} "
              f"raw={str(data)[:400]}")
    # Returns (reply, full raw response) so callers can trace the interaction
    return content, data


def ask_ollama_text(history, user_text):
    """Back-compat helper: reply text only."""
    return ask_ollama(history, user_text)[0]


def check_ollama():
    try:
        tags = _get_json("http://127.0.0.1:11434/api/tags", timeout=5)
    except Exception:
        sys.exit("Ollama isn't responding. Start it first:  ollama serve   (or open the Ollama app)")
    names = [m["name"] for m in tags.get("models", [])]
    if not any(n.startswith("gemma4") for n in names):
        sys.exit(f"gemma4:latest not found. `ollama list` shows: {names or 'no models'}")


def clean_for_speech(text: str) -> str:
    text = re.sub(r"[*_`#>\[\]()]", "", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def split_sentences(text: str):
    return [s.strip() for s in re.split(r"(?<=[.!?])\s+", text) if s.strip()]


# ---------------------------------------------------------------- TTS
KOKORO_VOICES = (
    "af_heart (default, US female), af_bella, af_nicole, af_sarah, af_sky, "
    "af_river, af_jessica, af_nova (US female); am_adam, am_michael, am_eric, "
    "am_liam, am_puck, am_onyx (US male); bf_emma, bf_isabella, bf_alice, "
    "bf_lily (UK female); bm_george, bm_lewis, bm_daniel, bm_fable (UK male). "
    "The lang_code follows the voice prefix: a=American, b=British."
)


class Speaker:
    """Kokoro if available, otherwise macOS `say` so the demo never hard-fails.

    voice:     Kokoro voice name (see KOKORO_VOICES), e.g. --voice am_michael
    say_voice: macOS `say` voice for the fallback / --tts say mode,
               e.g. --say-voice Daniel  (list all:  say -v '?' )
    """

    def __init__(self, mode="auto", voice="af_heart", say_voice="Samantha"):
        self.mode, self.voice, self.say_voice, self.pipeline = mode, voice, say_voice, None
        if mode in ("auto", "kokoro"):
            try:
                from kokoro import KPipeline
                # Kokoro lang must match the voice: af_/am_ = 'a', bf_/bm_ = 'b'
                lang = "b" if voice.startswith(("bf_", "bm_")) else "a"
                self.pipeline = KPipeline(lang_code=lang)
                print(f"TTS: Kokoro (voice: {voice})")
            except Exception as e:
                if mode == "kokoro":
                    sys.exit(f"Kokoro failed to load: {e}")
                print(f"TTS: Kokoro unavailable ({e.__class__.__name__}), falling back to macOS say")
        if self.pipeline is None:
            print(f"TTS: macOS say (voice: {say_voice})")

    def say(self, text: str):
        for sentence in split_sentences(text):
            if self.pipeline is not None:
                self._kokoro(sentence)
            else:
                subprocess.run(["say", "-v", self.say_voice, "-r", "185", sentence], check=False)

    def _kokoro(self, sentence: str):
        import sounddevice as sd
        for _, _, audio in self.pipeline(sentence, voice=self.voice, speed=1.0):
            sd.play(audio, samplerate=24000)
            sd.wait()


# ---------------------------------------------------------------- main loop
def main():
    ap = argparse.ArgumentParser(description="Live speech demo — gemma4:latest on M1 Pro 16GB")
    ap.add_argument("--mode", choices=["vad", "ptt", "manual"], default="vad", help="vad=hands-free, ptt=Enter then talk (silence ends), manual=Enter starts AND Enter ends the turn")
    ap.add_argument("--whisper", default="base.en", help="base.en (default, light) or small.en (more accurate, heavier)")
    ap.add_argument("--tts", choices=["auto", "kokoro", "say"], default="auto")
    ap.add_argument("--voice", default="af_heart", help="Kokoro voice, e.g. am_michael, af_bella, bm_george (see README for the list)")
    ap.add_argument("--say-voice", default="Samantha", help="macOS say voice for --tts say / fallback, e.g. Alex, Daniel (list: say -v '?')")
    ap.add_argument("--llm", choices=["ollama", "groq"], default="ollama", help="LLM backend: local Ollama (default) or Groq cloud free tier")
    ap.add_argument("--groq-model", default="openai/gpt-oss-120b", help="Groq model id, e.g. openai/gpt-oss-20b")
    ap.add_argument("--text", action="store_true", help="type instead of talking (pipeline test)")
    ap.add_argument("--trace", action=argparse.BooleanOptionalAction, default=True,
                    help="trace LLM interactions to traces/trace_*.jsonl (default on; --no-trace to disable)")
    args = ap.parse_args()

    backend = configure_llm(args.llm, args.groq_model)
    if backend == "groq":
        print(f"LLM backend: Groq cloud — {GROQ_MODEL} (free tier; local Gemma is the 429 fallback)")
        try:
            check_ollama()
        except SystemExit:
            print("Note: local Ollama isn't running, so the rate-limit fallback is unavailable this session")
    else:
        check_ollama()
    if TRACING_PACKAGE_MISSING:
        print("⚠️  Tracing keys are set but the tracing package isn't installed — "
              "run: .venv/bin/pip install -r requirements-tracing.txt  (using local JSONL only for now)")
    elif TRACING_BACKEND == "langfuse":
        print(f"Langfuse tracing ON — host: {os.environ.get('LANGFUSE_HOST', 'https://cloud.langfuse.com')} "
              "(local JSONL trace is also written)")
    elif TRACING_BACKEND == "langsmith":
        print("LangSmith tracing ON (local JSONL trace is also written)")
    tracer = TraceLog(enabled=args.trace, app="voice_demo")
    print(f"Model: {llm_label()} | num_ctx=4096 | whisper={args.whisper} | mode={args.mode}")
    print("Tip for 16GB: close Cursor/Chrome for the smoothest run. Say 'quit' to exit.\n")
    tracer.log("session_start", model=llm_label(), mode=args.mode, whisper=args.whisper,
               tts=args.tts, text_mode=args.text, system_prompt=SYSTEM_PROMPT,
               options={"num_ctx": 4096, "num_predict": 512, "think": False})

    speaker = Speaker(mode=args.tts, voice=args.voice, say_voice=args.say_voice)
    transcriber = None if args.text else Transcriber(args.whisper)
    history = []
    turn = 0

    while True:
        try:
            if args.text:
                user_text = input("You (type): ").strip()
            else:
                if args.mode == "manual":
                    audio = record_manual()
                else:
                    if args.mode == "ptt":
                        input("Press Enter, then talk...")
                    audio = record_until_silence()
                if audio is None:
                    continue
                t0 = time.time()
                user_text = transcriber.transcribe(audio)
                stt_s = round(time.time() - t0, 2)
                print(f"   [stt {stt_s:.1f}s] You: {user_text}")
                tracer.log("stt", turn=turn + 1, seconds=stt_s, transcript=user_text,
                           audio_seconds=round(len(audio) / SAMPLE_RATE, 2))
            if not user_text:
                continue
            if user_text.lower().strip(".! ") in ("quit", "exit", "stop", "goodbye"):
                tracer.log("session_end", turn=turn, reason="quit_word")
                speaker.say("Goodbye!")
                flush_traces()
                break

            turn += 1
            t0 = time.time()
            raw_reply, raw_data = ask_ollama(history, user_text)
            llm_s = round(time.time() - t0, 2)
            reply = clean_for_speech(raw_reply)
            print(f"   [llm {llm_s:.1f}s] Gemma: {reply}")
            tracer.log("llm", turn=turn, seconds=llm_s,
                       model=raw_data.get("model", llm_label()),
                       via_fallback=(LLM_BACKEND == "groq" and raw_data.get("model") == MODEL),
                       messages_sent=[{"role": "system", "content": SYSTEM_PROMPT}] + history
                                     + [{"role": "user", "content": user_text}],
                       reply_raw=raw_reply, reply_spoken=reply,
                       metrics=ollama_metrics(raw_data))
            if not reply:
                tracer.log("error", turn=turn, kind="empty_reply", raw=str(raw_data)[:1000])
                print("   (empty reply — see [debug] line above, paste it to Zuck; not adding to history)\n")
                continue

            history += [{"role": "user", "content": user_text},
                        {"role": "assistant", "content": reply}]
            # Local Gemma (4096 ctx, 16GB): keep only the last 6 turns.
            # Groq (128K ctx): keep the whole conversation — the model can
            # actually use it, and long sessions stay coherent.
            history = history[-200:] if LLM_BACKEND == "groq" else history[-12:]

            t0 = time.time()
            speaker.say(reply)
            tts_s = round(time.time() - t0, 2)
            print(f"   [tts+play {tts_s:.1f}s]\n")
            tracer.log("tts", turn=turn, seconds=tts_s, text=reply)
        except KeyboardInterrupt:
            print("\nBye.")
            flush_traces()
            break


if __name__ == "__main__":
    main()
