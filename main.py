import json
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

from flask import Flask, Response, jsonify, request
from flask_limiter import Limiter
from flask_limiter.util import get_remote_address

import detection

app = Flask(__name__)

# Rate limiting, keyed by client IP, held in process memory (single worker).
# Submissions and appeals run relatively expensive work (an LLM call / a log
# rewrite), so each caller gets a tight per-endpoint budget.
limiter: Limiter = Limiter(
    key_func=get_remote_address,
    app=app,
    storage_uri="memory://",
)

# A single submission record. Values are JSON scalars.
LogEntry = dict[str, str | float | bool | None]

# Audit log: one JSON object per line (JSON Lines) so submissions can be
# appended cheaply and the last N read back without parsing the whole file.
LOG_DIR: Path = Path(__file__).resolve().parent / "logs"
LOG_FILE: Path = LOG_DIR / "audit.jsonl"


def append_log(entry: LogEntry) -> None:
    """Append a single submission record to the audit log."""
    LOG_DIR.mkdir(exist_ok=True)
    with LOG_FILE.open("a", encoding="utf-8") as f:
        _ = f.write(json.dumps(entry) + "\n")


def read_all_logs() -> list[LogEntry]:
    """Return every audit-log entry, oldest first."""
    if not LOG_FILE.exists():
        return []
    with LOG_FILE.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def write_all_logs(entries: list[LogEntry]) -> None:
    """Rewrite the whole audit log (used when an appeal mutates an entry)."""
    LOG_DIR.mkdir(exist_ok=True)
    with LOG_FILE.open("w", encoding="utf-8") as f:
        for entry in entries:
            _ = f.write(json.dumps(entry) + "\n")


def read_last_logs(n: int) -> list[LogEntry]:
    """Return the last n log entries (oldest first, most recent last)."""
    return read_all_logs()[-n:]


@app.route("/submit", methods=["POST"])
@limiter.limit("10 per minute")
@limiter.limit("100 per day")
def submit() -> tuple[Response, int]:
    """Run attribution analysis on a piece of text and log the decision.

    Input JSON: {"text": str, "creator_id": str}. Returns the attribution
    result, confidence, and the plain-language transparency label.
    """
    data: dict[str, object] = request.get_json(silent=True) or {}
    text: object = data.get("text")
    creator_id: object = data.get("creator_id")

    if not isinstance(text, str) or not text.strip():
        error: LogEntry = {"error": "field 'text' (non-empty string) is required"}
        return jsonify(error), 400

    result: dict[str, str | float | int] = detection.analyze(text)

    # Every entry carries (at least): timestamp, content_id, label (attribution
    # result), confidence, both signal scores, and whether an appeal was filed.
    entry: LogEntry = {
        "content_id": str(uuid4()),
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "creator_id": str(creator_id) if creator_id is not None else None,
        "text": text,
        "label": str(result["label"]),          # attribution result
        "confidence": float(result["confidence"]),
        "signal_alpha": float(result["alpha"]),  # signal 1: LLM stylistic AI-likeness
        "signal_beta": int(result["beta"]),      # signal 2: AI-slop word/phrase count
        "word_count": int(result["word_count"]),
        "transparency_label": str(result["transparency_label"]),
        "appeal_filed": False,
        "appeal_status": "none",  # "none" | "under review" | "approved" | "denied"
    }

    append_log(entry)
    return jsonify(entry), 200


@app.route("/appeal", methods=["POST"])
@limiter.limit("5 per minute")
@limiter.limit("50 per day")
def appeal() -> tuple[Response, int]:
    """Let a creator contest a classification.

    Input JSON: {"content_id": str, "creator_reasoning": str}. Records the
    reasoning alongside the original decision and sets the submission's status
    to "under review" for a human moderator. Only submissions labelled
    "AI-generated" can be appealed, and only once (while status is "none").
    """
    data: dict[str, object] = request.get_json(silent=True) or {}
    content_id: object = data.get("content_id")
    creator_reasoning: object = data.get("creator_reasoning")

    if not isinstance(content_id, str) or not content_id.strip():
        err1: LogEntry = {"error": "field 'content_id' (string) is required"}
        return jsonify(err1), 400
    if not isinstance(creator_reasoning, str) or not creator_reasoning.strip():
        err2: LogEntry = {"error": "field 'creator_reasoning' (string) is required"}
        return jsonify(err2), 400

    entries: list[LogEntry] = read_all_logs()
    target_index: int = next(
        (i for i, e in enumerate(entries) if e.get("content_id") == content_id),
        -1,
    )
    if target_index == -1:
        err3: LogEntry = {
            "error": f"no submission found with content_id '{content_id}'"
        }
        return jsonify(err3), 404

    entry: LogEntry = entries[target_index]
    if entry.get("label") != "AI-generated":
        err_label: LogEntry = {
            "error": "only submissions labelled 'AI-generated' can be appealed",
            "content_id": content_id,
            "label": entry.get("label"),
        }
        return jsonify(err_label), 409

    status: str | float | bool | None = entry.get("appeal_status")
    if status != "none":
        err4: LogEntry = {
            "error": "this submission has already been appealed",
            "content_id": content_id,
            "appeal_status": status,
        }
        return jsonify(err4), 409

    entry["appeal_filed"] = True
    entry["appeal_status"] = "under review"
    entry["appeal_reasoning"] = creator_reasoning
    entry["appeal_timestamp"] = datetime.now(timezone.utc).isoformat()
    entries[target_index] = entry
    write_all_logs(entries)

    return jsonify(entry), 200


@app.errorhandler(429)
def ratelimit_exceeded(error: Exception) -> tuple[Response, int]:
    """Return rate-limit rejections as JSON to match the rest of the API."""
    body: LogEntry = {
        "error": "rate limit exceeded",
        "detail": str(getattr(error, "description", "too many requests")),
    }
    return jsonify(body), 429


@app.route("/appeals", methods=["GET"])
def appeals() -> tuple[Response, int]:
    """Moderator view: every submission that has a filed appeal.

    This is the queue a human reviewer works from - each item carries the
    original text, the confidence score, both signals, and the creator's
    reasoning, i.e. everything needed to accept or deny the appeal.
    """
    pending: list[LogEntry] = [e for e in read_all_logs() if e.get("appeal_filed")]
    return jsonify(pending), 200


@app.route("/log", methods=["GET"])
def log() -> tuple[Response, int]:
    """Return the three most recent submissions from the audit log."""
    return jsonify(read_last_logs(3)), 200


def main() -> None:
    app.run(debug=True)


if __name__ == "__main__":
    main()
