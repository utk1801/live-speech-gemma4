#!/usr/bin/env python3
"""
Voice Mock Interviewer — reuses the voice_demo pipeline (Whisper + gemma4 + Kokoro).

Design (per the three fixes agreed for this mode):
  1. Structured state, not raw history: after each question we keep only
     {topic, score, one-line summary}. That compact state is fed into later
     prompts, so a 5-question interview fits easily in num_ctx=4096 and the
     interviewer can reference your earlier answers.
  2. Technical vocabulary: Whisper gets an initial_prompt full of the terms
     in these questions (DPoP, RFC 8693, ID-JAG, token bucket...) and this
     mode defaults to small.en (base.en with --whisper base.en).
  3. Two reply registers: short spoken follow-ups/feedback during the
     interview; a longer written scorecard at the end (saved, and a short
     version is spoken).

Tracing: every LLM call is logged via voice_demo.TraceLog to
  traces/trace_interview_<timestamp>.jsonl
and a human-readable transcript + scores is saved to
  interviews/interview_<timestamp>.md

Usage:
  bash interview.sh                 # voice, 5 questions, small.en
  bash interview.sh --mode ptt      # push-to-talk
  bash interview.sh --questions 2   # quick 2-question test
  bash interview.sh --text          # type answers (pipeline test)
"""
import argparse
import datetime
import json
import os
import sys
import time

import voice_demo as _vd
from voice_demo import (MODEL, SAMPLE_RATE, Speaker, TRACING_BACKEND,
                        TRACING_PACKAGE_MISSING, TraceLog, Transcriber,
                        check_ollama, clean_for_speech, configure_llm, llm_chat, llm_label,
                        flush_traces, ollama_metrics, record_manual, record_until_silence)

VOCAB_PROMPT = (
    "consistent hashing, virtual nodes, quorum, fan-out, idempotency key, "
    "dead-letter queue, consumer group, offset, chunk, delta sync, "
    "rate limiter, token bucket, fixed window, sliding window log, Redis, "
    "distributed systems, idempotent, concurrency, thread safety, latency, "
    "throughput, agent identity, delegation, passkeys, WebAuthn, SCIM provisioning, "
    "refresh token rotation, idempotency key, cache invalidation, multi-region, Oracle Cloud Infrastructure."
)

QUESTIONS = [
    {
        "topic": "Token bucket rate limiter",
        "question": "Let's start with rate limiting. Explain how a token bucket rate limiter works, and how you would implement it.",
        "followup_hint": "Ask about one of: burst handling vs fixed window, refill strategy (continuous vs interval), or thread safety of the implementation.",
        "key_points": "tokens refill at a fixed rate; bucket capacity caps burst size; a request consumes a token or is rejected/queued; capacity and refill rate are the two tuning knobs; implementation needs atomic check-and-consume under concurrency",
    },
    {
        "topic": "Distributed rate limiting",
        "question": "Now scale it up. Your rate limiter runs on many servers behind a load balancer. How do you keep the limits accurate across all of them?",
        "followup_hint": "Ask about one of: Redis/Lua atomic scripts, race conditions between check and increment, accuracy vs latency trade-offs, or what happens when the central store is down.",
        "key_points": "per-instance limits are inaccurate (limit x N servers); centralised store (e.g. Redis) with atomic operations or Lua scripts; token bucket state in the store; trade-off: extra network hop/latency and a dependency vs accuracy; fallbacks: local approximate limits, gossip/eventual consistency",
    },
    {
        "topic": "System design: agent identity platform",
        "question": "Last one, a design question. Design an identity platform for AI agents in a large company: agents are created by teams, act for users and for each other, and every action must be auditable. Walk me through the main components and the hard problems.",
        "followup_hint": "Ask about one of: agent registration/provisioning and identity lifecycle, delegation chains when agents call agents, revocation, or audit log design.",
        "key_points": "agent registry with lifecycle (provisioning, rotation, deprovisioning); identity issuance (workload identity, short-lived credentials); delegation via token exchange with explicit actor chains; policy/authorization point for scopes; revocation story; tamper-evident audit trail linking user -> agent -> sub-agent -> action; human accountability for agent actions",
    },
]

INTERVIEWER_SYSTEM = (
    "You are a senior staff engineer conducting a mock technical interview, speaking out loud. "
    "Be warm but probing, like a real interviewer. Keep every spoken reply to 1 or 2 short plain "
    "sentences. No markdown, no lists, no code. Ask exactly what you are instructed to ask and "
    "nothing extra."
)


# ---------------------------------------------------------------------------
# Rotating question bank (added 2026-12-03 at the user's request).
# QUESTIONS above are the original core 5 (kept first, in order, for
# --fixed benchmark mode). BANK_EXTRA adds 10 more across the same areas.
# Each session draws --questions N from core+extra, weighted toward
# never-asked topics and low past scores (see select_questions), with at
# most 2 questions per area. History lives in interviews/history.json.
BANK_EXTRA = [
    {
        "topic": "Rate limiting algorithms compared",
        "area": "Rate limiting",
        "question": "Compare fixed window, sliding window log, sliding window counter, token bucket and leaky bucket. Which would you pick for a public API, and why?",
        "followup_hint": "Ask about one of: the boundary burst problem of fixed windows, memory cost of the sliding window log, or how their choice behaves under a flash crowd.",
        "key_points": "fixed window is cheap but allows 2x burst at window edges; sliding window log is exact but stores a timestamp per request (memory heavy); sliding window counter approximates with weighted counters; token bucket allows controlled bursts up to capacity; leaky bucket smooths output to a constant rate; a public API usually wants token bucket or sliding counter for fairness plus burst tolerance",
    },
    {
        "topic": "Passkeys and WebAuthn",
        "area": "Identity",
        "question": "Explain how passkeys work under the hood, and why they are phishing-resistant in a way passwords and TOTP codes are not.",
        "followup_hint": "Ask about one of: synced vs device-bound passkeys, the role of the origin in the signed challenge, or account recovery when a device is lost.",
        "key_points": "WebAuthn: per-site asymmetric key pair created at registration, private key never leaves the authenticator; authentication signs a server challenge together with the origin (RP ID), so a lookalike phishing domain gets a signature for the wrong origin and fails; no shared secret to leak from a server breach; attestation and user verification (biometric/PIN) are separate concepts",
    },
    {
        "topic": "JWT pitfalls",
        "area": "Security",
        "question": "JWTs are everywhere. What are the classic ways JWT validation goes wrong in production systems?",
        "followup_hint": "Ask about one of: the revocation problem for stateless tokens, kid/jku header injection, or clock skew on exp checks.",
        "key_points": "alg confusion (none, or RS256 verified as HS256 with the public key); trusting kid/jku/x5u headers (injection, SSRF); not pinning issuer and audience; missing or lax exp validation and clock skew; sensitive data in the payload (it is only base64); revocation is hard for stateless JWTs — mitigations are short lifetimes, denylists, or introspection for high-risk calls",
    },
    {
        "topic": "SCIM provisioning and deprovisioning",
        "area": "Identity platform",
        "question": "A company onboards and offboards thousands of employees into hundreds of SaaS apps. How does SCIM help, and where do deprovisioning failures actually hurt?",
        "followup_hint": "Ask about one of: soft delete vs hard delete semantics, group-based assignment, or what happens when a downstream app ignores the deactivate call.",
        "key_points": "SCIM 2.0 standardises user/group CRUD between the IdP and service providers (create, update, deactivate, group membership); the IdP driven by the HR source of truth is authoritative; deprovisioning lag or failure leaves orphan accounts with live access after termination — the real risk; needs reconciliation jobs, soft-delete (active=false) handling, and per-app verification, not fire-and-forget",
    },
    {
        "topic": "Idempotency and retries",
        "area": "Distributed systems",
        "question": "A client retries a payment request after a timeout. How do you make sure the customer is not charged twice?",
        "followup_hint": "Ask about one of: where the idempotency record lives relative to the transaction, how long keys are retained, or what exactly-once really means here.",
        "key_points": "exactly-once delivery is impossible; the goal is effectively-once processing: client supplies an idempotency key, server stores key + result atomically with the state change (same transaction / unique constraint), retries return the stored result instead of re-executing; keys need expiry/retention; distinguish retryable from non-retryable failures; the same pattern applies to token issuance and provisioning calls",
    },
    {
        "topic": "Caching and invalidation at scale",
        "area": "Distributed systems",
        "question": "Your API is read-heavy and the database is melting. Walk me through adding a cache — and how it goes wrong.",
        "followup_hint": "Ask about one of: cache stampede/thundering herd, TTL vs event-driven invalidation, or caching authorization decisions specifically.",
        "key_points": "cache-aside vs write-through/read-through trade-offs; TTL-based staleness windows vs explicit invalidation on write; stampede protection (locks, request coalescing, jittered TTLs); negative caching; the dangerous case is caching authorization/permission data — staleness becomes a security bug (revoked access still honoured), so auth data needs short TTLs or event-driven purge; measure hit ratio and watch for hot keys",
    },
    {
        "topic": "System design: multi-region authentication",
        "area": "System design",
        "question": "Design authentication for a global service running active-active in three regions. Users should log in with low latency anywhere, and a region failure should not log everyone out.",
        "followup_hint": "Ask about one of: where session state lives and how it replicates, local token validation vs introspection across regions, or failover behaviour for the identity provider itself.",
        "key_points": "prefer stateless access tokens validated locally with cached JWKS so validation survives regional partitions; session/refresh state needs multi-region replication with a clear consistency story (and conflict handling); identity data replication lag vs login correctness; anycast/DNS routing to the nearest healthy region; key rotation must propagate globally; revocation lists are the hard part — bounded staleness is usually the honest answer",
    },
    {
        "topic": "Secrets management and rotation",
        "area": "Security",
        "question": "A large engineering org has API keys and database credentials scattered across services. How do you get secrets under control, and how does rotation work without downtime?",
        "followup_hint": "Ask about one of: dynamic short-lived secrets vs stored static ones, what happens when the secrets manager itself is down, or detecting leaked secrets in repos.",
        "key_points": "central vault with access policy per workload identity (no long-lived static creds in env files/repos); dynamic secrets issued on demand with short TTLs (e.g. per-instance database users) shrink the blast radius; rotation uses overlap: issue new, deploy, verify, revoke old — never a hard cutover; audit every read; break-glass and caching strategy for vault outages; scanning for leaks in code and CI",
    },
    {
        "topic": "System design: URL shortener",
        "area": "System design",
        "question": "Design a URL shortener like bit.ly. It has to handle a hundred million redirects a day with very low latency. Walk me through it.",
        "followup_hint": "Ask about one of: collision handling for generated codes, the read path and caching, abuse/spam links, or analytics without slowing the redirect.",
        "key_points": "read-heavy (roughly 100:1 read/write); short code from base62 encoding of an ID or a hash with collision handling; pre-generating unique IDs (or a key-generation service) avoids write collisions; redirect path is a cache lookup (Redis/CDN) then a 301/302 — 302 if click analytics matter; store is a simple KV by code; scale reads with replicas and edge caching; expiry and abuse checks are secondary write-path concerns",
    },
    {
        "topic": "System design: unique ID generator",
        "area": "System design",
        "question": "Design a distributed unique ID generator for a large system — IDs must be unique across data centres, roughly sortable by time, and generated with no coordination on the hot path.",
        "followup_hint": "Ask about one of: clock skew between machines, what happens when a machine's sequence overflows, or why not just use UUIDs or a database auto-increment.",
        "key_points": "Snowflake-style layout: timestamp bits + machine/worker ID bits + per-millisecond sequence bits; uniqueness comes from the worker ID partition, sortability from the timestamp prefix; no coordination because each worker owns its ID space; failure modes: clock moving backwards (wait or refuse), worker ID assignment/reuse, sequence overflow within a millisecond; UUIDs are coordination-free but not sortable and index-unfriendly; DB auto-increment is a single point of contention/failure",
    },
    {
        "topic": "System design: message queue",
        "area": "System design",
        "question": "Design a distributed message queue like Kafka or SQS: producers publish events, many consumer groups process them independently, and nothing should be lost if a consumer crashes.",
        "followup_hint": "Ask about one of: ordering guarantees and where they break, how a partition is assigned when consumers scale up or down, or poison messages and dead-letter queues.",
        "key_points": "append-only partitioned log gives throughput and per-partition ordering (global ordering is the expensive exception); consumers track offsets, so a crash resumes from the last committed offset (at-least-once; consumers must be idempotent); consumer groups divide partitions for parallel processing, rebalancing on membership change; retention decouples producers from slow consumers; visibility timeout / ack model for queue-style systems; dead-letter queue for poison messages; replication across brokers for durability",
    },
    {
        "topic": "System design: news feed",
        "area": "System design",
        "question": "Design the home timeline for a social app with hundreds of millions of users. People follow thousands of accounts, including a few celebrities with tens of millions of followers.",
        "followup_hint": "Ask about one of: the celebrity problem specifically, where ranking happens, or how deletions and edits propagate to pre-built feeds.",
        "key_points": "the core choice is fan-out on write (precompute each follower's feed at post time — fast reads, expensive writes) vs fan-out on read (assemble at read time — cheap writes, expensive reads); pure fan-out on write explodes for celebrities, so the standard answer is hybrid: push for normal users, pull for celebrities, merged at read; feed store is a per-user list of post IDs in a cache/KV, posts themselves fetched by ID; ranking can start chronological, with a separate ranking layer later; pagination by cursor, not offset",
    },
    {
        "topic": "System design: distributed key-value store",
        "area": "Distributed systems",
        "question": "Design a distributed key-value store that stays available during network partitions. How do you place data, replicate it, and decide what consistency a read gets?",
        "followup_hint": "Ask about one of: what happens during a partition when two sides accept writes for the same key, how nodes detect each other's failure, or read repair vs anti-entropy.",
        "key_points": "consistent hashing with virtual nodes places keys and spreads load/re-rebalances with minimal movement; replication factor N with quorum reads/writes (W+R>N for strong-ish consistency); CAP: during a partition you choose availability with eventual consistency or consistency by refusing writes; conflict resolution via versioning (vector clocks / last-write-wins with its data-loss caveat); gossip for membership and failure detection; read repair and Merkle-tree anti-entropy heal replicas; hinted handoff covers temporarily down nodes",
    },
    {
        "topic": "System design: file sync (Dropbox)",
        "area": "System design",
        "question": "Design a Dropbox-style file sync service: users edit files on multiple devices, files can be gigabytes, and bandwidth is precious.",
        "followup_hint": "Ask about one of: how sync conflicts are resolved when two devices edit offline, resumable uploads, or notifying other devices that a file changed.",
        "key_points": "split files into chunks (around 4MB) and sync only changed chunks (delta sync via rolling hashes, rsync-style) instead of whole files; content-addressed chunk storage deduplicates across users and versions; a metadata service tracks file-to-chunk mapping and versions, clients watch it (long polling/websockets) for changes; resumable, chunk-level uploads; conflicts produce a conflicted copy rather than silent overwrite (last-writer-wins only for the metadata pointer, with version history); encryption and integrity via chunk hashes",
    },
]

_AREA_BY_TOPIC = {
    "Token bucket rate limiter": "Rate limiting",
    "Distributed rate limiting": "Rate limiting",
    "System design: agent identity platform": "System design",
}
for _q in QUESTIONS:
    _q.setdefault("area", _AREA_BY_TOPIC.get(_q["topic"], "General"))
QUESTION_BANK = QUESTIONS + BANK_EXTRA


def llm_call(tracer, turn_label, system, user, json_mode=False, num_predict=220):
    """One traced Ollama call for the interviewer."""
    payload = {
        "model": MODEL,
        "messages": [{"role": "system", "content": system},
                     {"role": "user", "content": user}],
        "stream": False,
        "think": False,
        "keep_alive": "10m",
        "options": {"num_ctx": 4096, "num_predict": num_predict, "temperature": 0.6},
    }
    if json_mode:
        payload["format"] = "json"
    t0 = time.time()
    data = llm_chat(payload, timeout=180)
    secs = round(time.time() - t0, 2)
    content = (data.get("message", {}).get("content") or "").strip()
    tracer.log("llm", label=turn_label, seconds=secs,
               model=data.get("model", llm_label()),
               via_fallback=(data.get("model") == MODEL and llm_label() != MODEL),
               messages_sent=payload["messages"], reply_raw=content,
               metrics=ollama_metrics(data))
    return content


def state_text(state):
    if not state:
        return "No questions completed yet."
    return "\n".join(f"- {s['topic']}: score {s['score']}/5 — {s['summary']}" for s in state)


def get_answer(args, transcriber, prompt_label):
    if args.text:
        return input(f"You (type, {prompt_label}): ").strip()
    if args.mode == "manual":
        audio = record_manual()
    else:
        if args.mode == "ptt":
            input("Press Enter, then answer...")
        audio = record_until_silence()
    if audio is None:
        return ""
    t0 = time.time()
    text = transcriber.transcribe(audio)
    print(f"   [stt {time.time()-t0:.1f}s] You: {text}")
    return text


HISTORY_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                            "interviews", "history.json")


def load_history():
    try:
        with open(HISTORY_PATH) as f:
            return json.load(f)
    except Exception:
        return {}


def save_history(state):
    """Fold a finished (or partial) session's scores into history.json."""
    if not state:
        return
    hist = load_history()
    today = datetime.date.today().isoformat()
    for s in state:
        h = hist.setdefault(s["topic"], {"asked": 0, "last_score": None, "last_date": None})
        h["asked"] += 1
        h["last_score"] = s["score"]
        h["last_date"] = today
    try:
        os.makedirs(os.path.dirname(HISTORY_PATH), exist_ok=True)
        with open(HISTORY_PATH, "w") as f:
            json.dump(hist, f, indent=2)
    except Exception:
        pass


def select_questions(n, fixed=False):
    """Pick n questions. --fixed: the original core 5, in order (benchmark
    mode). Otherwise a weighted draw from the whole bank: never-asked
    topics weigh most, low last scores weigh more, and at most 2 questions
    per area so a session stays varied."""
    import random
    if fixed:
        return QUESTION_BANK[: max(1, min(n, len(QUESTION_BANK)))]
    hist = load_history()

    def weight(q):
        h = hist.get(q["topic"])
        if not h:
            return 10.0                      # never asked — top priority
        w = 2.0 + (5 - (h.get("last_score") or 3)) * 1.5
        w += max(0, 3 - h.get("asked", 0))  # less-asked rises
        return max(w, 0.5)

    pool = list(QUESTION_BANK)
    picked, area_count = [], {}
    while pool and len(picked) < n:
        weights = [weight(q) for q in pool]
        q = random.choices(pool, weights=weights, k=1)[0]
        pool.remove(q)
        if area_count.get(q["area"], 0) >= 2 and len(pool) >= (n - len(picked)):
            continue                         # keep the session varied
        picked.append(q)
        area_count[q["area"]] = area_count.get(q["area"], 0) + 1
    return picked


def main():
    ap = argparse.ArgumentParser(description="Voice Mock Interviewer — gemma4:latest")
    ap.add_argument("--mode", choices=["vad", "ptt", "manual"], default="vad", help="vad=hands-free, ptt=Enter then talk (silence ends), manual=Enter starts AND Enter ends your answer")
    ap.add_argument("--whisper", default="small.en", help="small.en (default for jargon) or base.en")
    ap.add_argument("--tts", choices=["auto", "kokoro", "say"], default="auto")
    ap.add_argument("--voice", default="af_heart", help="Kokoro voice, e.g. am_michael, af_bella, bm_george")
    ap.add_argument("--say-voice", default="Samantha", help="macOS say voice for --tts say / fallback, e.g. Alex, Daniel")
    ap.add_argument("--llm", choices=["ollama", "groq"], default="ollama", help="LLM backend: local Ollama (default) or Groq cloud free tier")
    ap.add_argument("--groq-model", default="openai/gpt-oss-120b", help="Groq model id, e.g. openai/gpt-oss-20b")
    ap.add_argument("--text", action="store_true", help="type answers instead of talking")
    ap.add_argument("--questions", type=int, default=5, help="how many questions to draw from the bank (default 5)")
    ap.add_argument("--fixed", action="store_true", help="benchmark mode: the first 5 bank questions, in order, every time")
    ap.add_argument("--trace", action=argparse.BooleanOptionalAction, default=True)
    args = ap.parse_args()

    backend = configure_llm(args.llm, args.groq_model)
    if backend == "groq":
        print(f"LLM backend: Groq cloud — {llm_label()} (free tier; local Gemma is the 429 fallback)")
        try:
            check_ollama()
        except SystemExit:
            print("Note: local Ollama isn't running, so the rate-limit fallback is unavailable this session")
    else:
        check_ollama()
    if TRACING_PACKAGE_MISSING:
        print("⚠️  Tracing keys are set but the tracing package isn't installed — "
              "run: .venv/bin/pip install -r requirements-tracing.txt  (using local JSONL only for now)")
    elif TRACING_BACKEND in ("langfuse", "langsmith"):
        print(f"{TRACING_BACKEND.capitalize()} tracing ON (local JSONL trace is also written)")
    tracer = TraceLog(enabled=args.trace, app="interview")
    speaker = Speaker(mode=args.tts, voice=args.voice, say_voice=args.say_voice)
    transcriber = None if args.text else Transcriber(args.whisper, initial_prompt=VOCAB_PROMPT)

    stamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    log_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "interviews")
    os.makedirs(log_dir, exist_ok=True)
    log_path = os.path.join(log_dir, f"interview_{stamp}.md")
    log = [f"# Mock Interview — {stamp}", f"Model: {llm_label()} | Whisper: {args.whisper} | Mode: {args.mode}", ""]

    def save_log():
        with open(log_path, "w") as f:
            f.write("\n".join(log) + "\n")

    state = []  # structured per-question state: {topic, score, summary}
    full_answers = []  # verbatim Q&A — used as context when the backend has room (Groq)
    questions = select_questions(max(1, args.questions), fixed=args.fixed)
    print("Today's questions: " + " | ".join(q["topic"] for q in questions))
    tracer.log("session_start", app="interview", model=llm_label(), whisper=args.whisper,
               mode=args.mode, questions=[q["topic"] for q in questions])

    intro = (f"Welcome to your mock interview. I will ask you {len(questions)} questions, "
             "with one follow-up each. Take your time, and think out loud. Let's begin.")
    print(f"\nInterviewer: {intro}\n")
    speaker.say(intro)

    for i, q in enumerate(questions, 1):
        header = f"Question {i} of {len(questions)}: {q['topic']}"
        print(f"\n=== {header} ===")
        log += [f"## Q{i}. {q['topic']}", f"**Question:** {q['question']}", ""]
        speaker.say(f"Question {i}. {q['question']}")

        answer = get_answer(args, transcriber, "your answer")
        if answer.lower().strip(".! ") in ("quit", "exit", "stop"):
            log.append("*(candidate ended the interview early)*")
            save_log()
            save_history(state)
            flush_traces()
            speaker.say("No problem, we will stop there. Your transcript so far is saved.")
            print(f"\nTranscript saved to: {log_path}")
            return
        log += [f"**Candidate:** {answer}", ""]

        # --- follow-up (generated from the answer + rubric + state) ---
        if _vd.LLM_BACKEND == "groq" and full_answers:
            prior = "\n\n".join(
                f"Q: {a['question']}\nCandidate answered: {a['answer']}\n"
                f"Follow-up answer: {a['followup_answer']} (scored {a['score']}/5)"
                for a in full_answers)
            context_block = ("Full interview so far (verbatim — if the candidate contradicts "
                             "something they said earlier, probe that):\n" + prior)
        else:
            context_block = f"Interview so far:\n{state_text(state)}"
        fu_prompt = (
            f"{context_block}\n\n"
            f"Current question: {q['question']}\nCandidate's answer: {answer}\n\n"
            f"Ask ONE short spoken follow-up question. Guidance: {q['followup_hint']} "
            "Output only the follow-up question, nothing else."
        )
        followup = clean_for_speech(llm_call(tracer, f"q{i}_followup", INTERVIEWER_SYSTEM, fu_prompt))
        if not followup:
            followup = "Can you go a level deeper on the hardest part of that design?"
        print(f"Interviewer (follow-up): {followup}")
        log += [f"**Follow-up:** {followup}", ""]
        speaker.say(followup)

        fu_answer = get_answer(args, transcriber, "follow-up answer")
        log += [f"**Candidate (follow-up):** {fu_answer}", ""]

        # --- scoring (JSON mode; rubric-grounded) ---
        score_prompt = (
            f"Question: {q['question']}\nKey points a strong answer covers: {q['key_points']}\n"
            f"Candidate's main answer: {answer}\nFollow-up answer: {fu_answer}\n\n"
            'Score this question from 1 to 5 (5 = staff-level, complete and precise). '
            'Respond with ONLY a JSON object: {"score": <1-5>, "summary": "<one line: what landed and what was missing>", '
            '"feedback": "<two short spoken sentences of feedback for the candidate>"}'
        )
        raw = llm_call(tracer, f"q{i}_score", "You are an interview evaluator. Output only JSON.",
                       score_prompt, json_mode=True, num_predict=300)
        try:
            verdict = json.loads(raw)
            score = int(verdict.get("score", 3))
            summary = str(verdict.get("summary", "")).strip()
            feedback = clean_for_speech(str(verdict.get("feedback", "")).strip())
        except Exception:
            tracer.log("error", label=f"q{i}_score_parse", raw=raw[:500])
            score, summary, feedback = 3, "Score parse failed — see trace.", clean_for_speech(raw)[:300]
        state.append({"topic": q["topic"], "score": score, "summary": summary})
        full_answers.append({"topic": q["topic"], "question": q["question"],
                             "answer": answer, "followup_answer": fu_answer,
                             "score": score})
        print(f"   [score {score}/5] {summary}")
        log += [f"**Score:** {score}/5 — {summary}", f"**Feedback:** {feedback}", ""]
        save_log()
        if feedback:
            speaker.say(feedback)

    # --- final scorecard ---
    if _vd.LLM_BACKEND == "groq" and full_answers:
        results_block = "\n\n".join(
            f"Q: {a['question']}\nAnswer: {a['answer']}\nFollow-up answer: {a['followup_answer']}\nScore: {a['score']}/5"
            for a in full_answers)
    else:
        results_block = state_text(state)
    card_prompt = (
        f"A mock interview just finished. Per-question results:\n{results_block}\n\n"
        "Write a final scorecard: overall assessment in 3 short sentences (this part will be spoken), "
        "then the candidate's two biggest strengths and two biggest gaps, each one line. Plain text, no markdown symbols."
    )
    card = llm_call(tracer, "final_scorecard", INTERVIEWER_SYSTEM, card_prompt, num_predict=400)
    avg = round(sum(s["score"] for s in state) / len(state), 1) if state else 0
    log += ["## Final scorecard", f"Average score: {avg}/5", "", card, ""]
    save_log()
    tracer.log("session_end", average_score=avg, state=state, log_path=log_path)
    save_history(state)

    flush_traces()
    print(f"\n=== Final scorecard (avg {avg}/5) ===\n{card}")
    print(f"\nTranscript saved to: {log_path}")
    print(f"Trace: {tracer.path}")
    # Speak only the opening of the scorecard (the assessment), not the whole thing
    spoken = " ".join(card.split(". ")[:3]).strip()
    speaker.say(f"That is the end of the interview. Your average score was {avg} out of 5. {spoken}")


if __name__ == "__main__":
    main()
