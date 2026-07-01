# Architecture Overview

Two modules: **`main.py`** is the Flask API (routing, validation, rate
limiting, audit log) and **`detection.py`** is the pure scoring pipeline (no
Flask, no I/O - easy to test in isolation).

The path a submission takes from input to transparency label:

```
POST /submit  { text, creator_id }
   │
   ├─ text missing / empty ─────────▶ 400 JSON error
   │
   ▼
detection.analyze(text)
   │   • Signal α : Groq LLM rubric (5 dims) → power-mean(p=3)   [0.00-1.00]
   │   • Signal β : slop word / phrase / pattern count           [0 → ∞]
   ▼
compute_confidence(α, β, word_count) = clamp(α + ramp·β/(β+6))
   │
   ▼
classify_label(confidence)  → "Original" | "Mixed" | "AI-generated"
transparency_label(...)     → plain-language sentence for the reader
   │
   ▼
append to logs/audit.jsonl  (timestamp, content_id, signals,
   │                         confidence, label, appeal fields)
   ▼
200 JSON  { content_id, label, confidence, transparency_label, … }
```

**Appeal path (creator disputes an `AI-generated` verdict):**

```
POST /appeal  { content_id, creator_reasoning }
   │
   ▼
look up content_id in the audit log
   │
   ├─ content not found ──────────▶ 404
   ├─ label is not AI-generated ──▶ 409   (only AI verdicts can be appealed)
   ├─ already appealed ───────────▶ 409
   │
   ▼
mark appeal_filed = true, appeal_status = "under review",
store reasoning + timestamp, rewrite the log
   │
   ▼
GET /appeals → moderator queue (text + confidence + both signals +
               creator reasoning, ready to accept / deny)
```

Every attribution and appeal is captured in the append-only audit log
(`logs/audit.jsonl`, one JSON object per line); `GET /log` surfaces the most
recent entries. Rate limits (`flask-limiter`, keyed per IP) sit in front of the
two write endpoints.

# Quick Testing

## 1. Prerequisites

- Python 3.14+
- [uv](https://docs.astral.sh/uv/) for dependency management
- A [Groq](https://console.groq.com/) API key - Signal 1 calls a Groq-hosted LLM

## 2. Setup

```bash
# from the project root
echo "GROQ_API_KEY=your_key_here" > .env   # gitignored - never commit this
uv sync                                     # install locked dependencies
```

## 3. Run the server

```bash
uv run python main.py
```

The API comes up on `http://127.0.0.1:5000` (Flask dev server, auto-reload on).

## 4. Endpoints

| Method & path  | Purpose |
|----------------|---------|
| `POST /submit` | Analyze text → attribution result, confidence, transparency label |
| `POST /appeal` | Contest an `AI-generated` verdict (moves it to `under review`) |
| `GET /appeals` | Moderator queue: every submission with a filed appeal |
| `GET /log`     | The 3 most recent audit-log entries |

> **PowerShell note:** `curl` there is an alias for `Invoke-WebRequest`. Use
> `curl.exe` (as written below) so the `-d`/`-H` flags work, and put each
> command on a single line (the `\` line-continuations below are for Bash).

## 5. Try the three verdicts

**Normal submission** - casual, human-written → `Original` (low confidence):

```bash
curl.exe -s -X POST http://localhost:5000/submit \
  -H "Content-Type: application/json" \
  -d '{"text": "ok so i finally tried that new ramen place downtown and honestly? underwhelming. the broth was fine but way too salty and i was thirsty for hours after.", "creator_id": "demo"}'
```
```jsonc
// "label": "Original", "confidence": ~0.1 (low), "signal_beta": 0
// "transparency_label": "Original - our analysis found no strong signs of AI generation ..."
```

**Suspicious submission** - slop-heavy, AI-style → `AI-generated` (high confidence):

```bash
curl.exe -s -X POST http://localhost:5000/submit \
  -H "Content-Type: application/json" \
  -d '{"text": "In the modern fast-paced world, leveraging artificial intelligence has become absolutely essential. Moreover, by harnessing robust and comprehensive frameworks, organizations can unlock unprecedented value. Furthermore, this underscores the pivotal role of embracing a holistic paradigm.", "creator_id": "demo"}'
```
```jsonc
// "label": "AI-generated", "confidence": 1.0, "signal_beta": high (many slop words)
// "transparency_label": "AI-generated - our analysis found strong signs of AI generation ..."
```

**Middle-ground** - formal but human → `Mixed` (genuinely uncertain):

```bash
curl.exe -s -X POST http://localhost:5000/submit \
  -H "Content-Type: application/json" \
  -d '{"text": "I have been thinking a lot about remote work lately. There are genuine tradeoffs - flexibility and no commute on one side, isolation and blurred boundaries on the other. Studies show productivity varies widely by individual and role type.", "creator_id": "demo"}'
```
```jsonc
// "label": "Mixed", "confidence": ~0.4 (mid-range / uncertain)
```

Signal 1 is an LLM rating, so confidence wobbles by a few hundredths run-to-run; the label bands are stable.

## 6. Walk through an appeal

Only `AI-generated` submissions can be appealed. Submit the **suspicious** text above,
copy its `content_id` from the response, then:

```bash
# 1. file the appeal (paste the real content_id)
curl.exe -s -X POST http://localhost:5000/appeal \
  -H "Content-Type: application/json" \
  -d '{"content_id": "PASTE-CONTENT-ID-HERE", "creator_reasoning": "I wrote this myself; I am a non-native English speaker and my style reads as formal."}'
# → "appeal_filed": true, "appeal_status": "under review"

# 2. see the moderator queue (text + confidence + signals + reasoning per item)
curl.exe -s http://localhost:5000/appeals
```

Guard rails (both return HTTP `409`):

```bash
# appealing an Original/Mixed item →
#   {"error": "only submissions labelled 'AI-generated' can be appealed", ...}
# appealing the same item twice →
#   {"error": "this submission has already been appealed", ...}
```

## 7. Inspect the audit log

```bash
curl.exe -s http://localhost:5000/log     # last 3 entries as JSON
cat logs/audit.jsonl                       # the full append-only trail
```

# Detection Signals

The pipeline uses **two independent signals** so that neither a stylistic
judgment nor a lexical count decides an attribution on its own.

## Signal α - LLM stylistic rating (0.00-1.00)

A Groq-hosted LLM scores the text against a five-part rubric, each dimension
rated 0.0 (absent) → 1.0 (strongly present):

| Dimension | Catches |
|-----------|---------|
| `generic_ai_phrasing`   | templated transitions and filler phrasing |
| `rhetorical_questions`  | rhetorical questions used as padding |
| `formatting_overuse`    | excessive em-dashes, bold, italics |
| `symmetric_structure`   | unnaturally balanced structure / uniform sentence rhythm |
| `vague_authority_tone`  | hedging + vague appeals ("studies show") with no lived detail |

The five sub-scores combine with a **power mean (p = 3)**, not a plain average.
A plain average dilutes a strong tell when the other dimensions score 0 (real
AI prose often spikes on one or two dimensions and is flat elsewhere); `max`
fixes that but throws away granularity. The power mean leans toward the
strongest tells while staying continuous. Asking for a rubric instead of a
single number also sidesteps the LLM's habit of anchoring on round values
(0.5, 0.7), so α lands on values like 0.34 or 0.58.

Runs at `temperature=0.0` against a per-model fallback chain (`gpt-oss-120b` →
`gpt-oss-20b` → `qwen3.6-27b` → `llama-3.3-70b`); Groq tracks rate limits
per-model, so a `429` on one model falls through to the next.

**What it misses:** the LLM is mildly nondeterministic (±a few hundredths); it
can flag formal human writing (non-native or academic authors) and can be
fooled by AI text that has been deliberately "humanized."

## Signal β - AI-slop lexical count (0 → ∞)

A deterministic count of matches against a curated vocabulary LLMs overuse:
~50 single "slop" words (`delve`, `tapestry`, `pivotal`, `underscore` …),
~15 multi-word phrases (`in today's fast-paced world`, `a testament to` …), and
a `not just X, but Y` contrast-pattern regex. The list is grounded in published
compilations of AI-overused terms and the
[slop-score](https://github.com/sam-paech/slop-score) project.

**Why a second signal:** β is transparent and reproducible - it can't
hallucinate, and it grounds the score in concrete evidence you can point at.

**What it misses:** it only knows the words on its list, so paraphrased AI that
avoids the vocabulary scores 0; conversely it can over-count a human who
legitimately writes "however" and "moreover." That is exactly why it is paired
with α and down-weighted on short texts (see Confidence Scoring).


# Confidence Scoring

The two signals combine into one score:

```
confidence = clamp( α  +  ramp · β / (β + K),  0.00, 1.00 )
      ramp = min(1, word_count / 12)     K = 6
```

- **α is the base.** A stylistic read alone can carry a text to ~1.0 or down to 0.
- **β *adds* evidence with diminishing returns.** `β / (β + 6)` saturates - the
  1st slop word moves the needle a lot, the 10th barely - so a couple of stray
  buzzwords can't by themselves brand a human as AI. (A deliberate divergence
  from planning.md's `e^β / word_count`, which snapped to 1.0 after a handful
  of hits.)
- **Short texts are forgiven.** Below 12 words there isn't enough evidence to
  trust β, so `ramp` scales it down linearly to avoid confident calls on
  fragments.

The score is intentionally easier to push *up* toward 1.0 than down toward 0.0:
missing AI content is worse for the platform than a human having to appeal.

## Is the score meaningful?

It is continuous and the bands are genuinely separated - not a disguised binary.
We validated it by running a fixed four-text battery (clearly-AI, clearly-human,
formal-human, lightly-edited-AI) and confirming each lands in the intuitively
correct band, then seeding 10 varied submissions spanning the full 0.00-1.00
range (see `logs/audit.jsonl`). Two real logged entries with very different
scores:

| Text | α | β | confidence | label |
|------|---|---|-----------|-------|
| "In today's fast-paced world, leveraging AI…" | 0.58 | 12 | **1.00** | AI-generated |
| "ok so i finally tried that new ramen place…"  | 0.06 | 0  | **0.06** | Original |

0.06 vs 1.00 produces categorically different labels and transparency copy - the
gap is real, not cosmetic.


# Transparency Label

The score maps to one of three labels by band, and each renders a plain-language
sentence for a non-technical reader. The raw confidence is an *AI-likelihood*,
surfaced as a percentage (`pct = round(confidence × 100)`).

| Confidence band | Label | Exact text displayed |
|-----------------|-------|----------------------|
| `0.00 - 0.30` | **Original** (high-confidence human) | `Original - our analysis found no strong signs of AI generation (about {pct}% AI-likelihood). This reads as human-written.` |
| `0.31 - 0.80` | **Mixed** (uncertain) | `Mixed - our analysis was inconclusive (about {pct}% AI-likelihood). This shows some hallmarks of AI writing, but not enough to judge its origin with confidence.` |
| `0.81 - 1.00` | **AI-generated** (high-confidence AI) | `AI-generated - our analysis found strong signs of AI generation (about {pct}% AI-likelihood).` |

The middle band is deliberately labelled **Mixed** rather than a fake "50/50" -
it tells the reader the tool is *uncertain*, the honest state for borderline
text, instead of forcing a binary verdict.


# Rate Limiting

Enforced with `flask-limiter`, keyed by client IP, stored in-process
(`memory://`):

| Endpoint | Limits | Why |
|----------|--------|-----|
| `POST /submit` | **10 / minute**, **100 / day** | Each call makes a paid Groq LLM request - the expensive, abusable path. 10/min is roomy enough for interactive testing but stops scraping/DoS; 100/day caps daily cost and bulk abuse from one source. |
| `POST /appeal` | **5 / minute**, **50 / day** | Appeals feed a human moderator queue, so volume should be low. 5/min blocks spamming the queue; 50/day is a generous ceiling for legitimate contests. |

`GET /log` and `GET /appeals` are read-only and unthrottled. Over-limit requests
get a JSON `429` (`{"error": "rate limit exceeded", ...}`) to match the rest of
the API.

**Caveats:** `memory://` is per-process, so limits are exact only with a single
worker (fine for this dev server; use `redis://` when scaling out). Keying on
`remote_addr` means a shared proxy/NAT would share one budget - behind a real
proxy you'd add `ProxyFix` to read the true client IP.


# Spec Reflection

**Where the spec helped:** planning.md forced me to design the system and its
workflow up front - an endpoint that ingests text, runs it through filtering to
flag potential signs of unoriginality, and returns a structured verdict. Having
that request-to-response path mapped out before writing code kept the
implementation focused and made the moving parts (signals, scoring, labels,
appeals) fall into place.

**Where the implementation diverged:** I originally planned to detect
AI-generated text purely with word filters and lexical/semantic matching
(what became Signal β). During the build I added an LLM stylistic rating
(Signal α) as a second, independent signal. The reasoning: a model that
*produces* AI-style text has a strong intuition for what reads as AI versus
human, catching structural and tonal tells that a fixed word list simply
can't. Pairing the two - a transparent lexical count and a nuanced stylistic
judgment - proved far more robust than either alone.


# Known Limitations

- **Non-native / ESL and formal academic writing → false positives.** Careful,
  formal prose with textbook transitions ("however," "furthermore") reads as
  AI-like to Signal α and can inflate β, pushing genuine human writing into
  *Mixed* or *AI-generated*. This is the exact case the appeals workflow exists
  for. Our seeded appeal is a non-native speaker contesting an AI-generated
  verdict.
- **"Humanized" / paraphrased AI → false negatives.** AI text edited to strip
  slop vocabulary scores β = 0, and if it also reads natural, α stays low - so
  it can slip through as *Original*. β only knows the words on its list.
- **Very short texts are under-determined.** Below ~12 words the `ramp` down-
  weights β and α has little to grab, so short fragments default toward
  *Original* regardless of true origin.
- **Domain buzzwords collide with the slop list.** Legitimate business, ML, or
  self-help writing naturally uses "leverage," "robust," "optimize," etc.,
  inflating β for authentic human authors in those domains.


# AI usage Section
<!-- at least 2 specific instances describing what you directed the AI to do and what you revised or overrode -->
1. I used Claude Code to build out the implementation as defined in planning.md. During testing, I then refined the alpha and beta parameters used to calculate how a piece of text gets labelled.
2. I directed Claude to make an initial implementation of the unigram/bigram/trigram filter for words commonly used in AI writing. I then revised with Claude to use a known online resource for more comprehensive filtering.