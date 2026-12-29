"""Privacy-safe Flask web application for Password Strength Classification (AI-ML-085).

Privacy guarantees:
- Raw passwords are NEVER printed, logged, persisted to disk, or echoed back in API responses.
- Batch CSV uploads are parsed strictly in memory; results return only masked passwords.
- All API responses carry `Cache-Control: no-store` headers.
"""

from __future__ import annotations

import csv
import io
import logging
import sys
from pathlib import Path
from typing import Any

import joblib
import numpy as np
from flask import Flask, Response, jsonify, render_template, request, send_file

SOURCE_DIR = Path(__file__).resolve().parent
if str(SOURCE_DIR) not in sys.path:
    sys.path.insert(0, str(SOURCE_DIR))

from config import CORE_FEATURES, ENCODINGS_TO_TRY, MODEL_DIR, PROJECT_ROOT
from features import extract_single_password_features

SAMPLE_CSV_PATH = PROJECT_ROOT / "sample_batch.csv"
MAX_AUDIT_ROWS = 5000
MAX_PREVIEW_ROWS = 200
CSV_FORMULA_PREFIXES = ("=", "+", "-", "@", "\t", "\r")

app = Flask(
    __name__,
    template_folder=str(SOURCE_DIR / "templates"),
    static_folder=str(SOURCE_DIR / "static"),
)
app.config["MAX_CONTENT_LENGTH"] = 5 * 1024 * 1024  # 5 MB limit
app.config["JSON_SORT_KEYS"] = False

# Silence verbose Werkzeug access logging that isn't needed (never logs bodies either way)
logging.getLogger("werkzeug").setLevel(logging.WARNING)


def _load_models() -> dict[str, dict[str, Any]]:
    models: dict[str, dict[str, Any]] = {}
    candidates = {
        "rf": MODEL_DIR / "random_forest_ovr_pipeline.joblib",
        "lr": MODEL_DIR / "logistic_regression_ovr_pipeline.joblib",
    }
    for key, path in candidates.items():
        if path.exists():
            bundle = joblib.load(path)
            models[key] = bundle
    if not models:
        best_path = MODEL_DIR / "best_model.joblib"
        if not best_path.exists():
            raise FileNotFoundError(
                f"No trained model found in {MODEL_DIR}. Run Source_Code/modeling.py first."
            )
        models["rf"] = joblib.load(best_path)
    return models


MODELS = _load_models()
DEFAULT_MODEL_KEY = "rf" if "rf" in MODELS else next(iter(MODELS.keys()))


def mask_password(password: str) -> str:
    """Return a privacy-safe masked representation (never reveals short or formula chars)."""
    length = len(password)
    if length == 0:
        return ""
    if length <= 3:
        return "*" * length

    first = password[0]
    if first in CSV_FORMULA_PREFIXES or first.isspace():
        first = "*"

    if length <= 7:
        return f"{first}{'*' * (length - 1)}"

    last = password[-1]
    if last in CSV_FORMULA_PREFIXES or last.isspace():
        last = "*"
    middle_len = min(length - 2, 10)
    return f"{first}{'*' * middle_len}{last}"


def generate_tips(feats: dict[str, float | int], pred_label: str) -> list[str]:
    """Generate concrete, actionable tips tailored to password length and structure."""
    tips: list[str] = []
    length = int(feats["length"])
    upper = int(feats["uppercase"])
    lower = int(feats["lowercase"])
    digit = int(feats["digit"])
    special = int(feats["special"])
    max_repeat = int(feats["max_repeat_run"])
    unique_chars = int(feats["unique_chars"])
    unique_ratio = float(feats["unique_ratio"])

    if length < 8:
        need_med = 8 - length
        need_strong = 14 - length
        word_m = "character" if need_med == 1 else "characters"
        tips.append(
            f"Add {need_med} more {word_m} to reach Medium (8+), or {need_strong} more to reach Strong (14+)."
        )
    elif length < 14:
        need_strong = 14 - length
        word_s = "character" if need_strong == 1 else "characters"
        tips.append(f"Add {need_strong} more {word_s} to reach Strong (14+).")

    if upper == 0:
        tips.append("Add at least 1 uppercase letter (A–Z).")
    if lower == 0:
        tips.append("Add at least 1 lowercase letter (a–z).")
    if digit == 0:
        tips.append("Add at least 1 digit (0–9).")
    if special == 0:
        tips.append("Add at least 1 special character (e.g., ! @ # $ % & *).")

    if max_repeat >= 3:
        tips.append(f"Break up repeated characters (longest identical run: {max_repeat}).")
    if length >= 6 and unique_ratio < 0.70:
        tips.append(
            f"Increase character variety (only {unique_chars} unique characters out of {length})."
        )

    if not tips and pred_label == "Strong":
        tips.append("Good length and character mix! Avoid common words, names, or reused passwords.")
    elif not tips:
        tips.append("Avoid dictionary words, keyboard sequences, or reusing passwords across sites.")

    return tips


def evaluate_password(password: str, model_key: str = DEFAULT_MODEL_KEY) -> dict[str, Any]:
    """Evaluate a single password strictly in memory and return anonymized results."""
    bundle = MODELS.get(model_key) or MODELS[DEFAULT_MODEL_KEY]
    model = bundle["model"]
    model_name = bundle["model_name"]
    feature_cols = bundle["feature_columns"]
    label_map = bundle["label_map"]

    feats = extract_single_password_features(password)
    vec = np.array([[feats[c] for c in feature_cols]], dtype=np.float64)

    pred_id = int(model.predict(vec)[0])
    pred_label = str(label_map[pred_id])
    raw_probs = model.predict_proba(vec)[0]
    probabilities = {
        str(label_map[i]): round(float(raw_probs[i]), 6)
        for i in range(len(raw_probs))
    }

    tips = generate_tips(feats, pred_label)

    return {
        "model_key": model_key if model_key in MODELS else DEFAULT_MODEL_KEY,
        "model_name": model_name,
        "strength": pred_label,
        "class_id": pred_id,
        "probabilities": probabilities,
        "features": {k: int(feats[k]) for k in CORE_FEATURES},
        "char_class_count": int(feats["char_class_count"]),
        "unique_chars": int(feats["unique_chars"]),
        "shannon_entropy_bits": round(float(feats["shannon_entropy"]), 2),
        "total_entropy_bits": round(float(feats["total_entropy_bits"]), 1),
        "tips": tips,
    }


def _decode_csv_bytes(raw_bytes: bytes) -> tuple[str, str]:
    for enc in ENCODINGS_TO_TRY:
        try:
            return raw_bytes.decode(enc, errors="strict"), enc
        except UnicodeDecodeError:
            continue
    return raw_bytes.decode("latin-1", errors="replace"), "latin-1"


def _parse_batch_csv(raw_bytes: bytes) -> tuple[list[str], dict[str, Any]]:
    """Parse passwords from uploaded CSV bytes entirely in memory, skipping bad lines."""
    text, encoding_used = _decode_csv_bytes(raw_bytes)
    reader = csv.reader(io.StringIO(text, newline=""))

    passwords: list[str] = []
    bad_lines = 0
    empty_rows = 0
    header_detected = False
    password_col_idx = 0
    expected_cols: int | None = None

    for row_idx, row in enumerate(reader):
        if not row or all(cell.strip() == "" for cell in row):
            empty_rows += 1
            continue

        if row_idx == 0:
            lowered = [cell.strip().lower().lstrip("\ufeff") for cell in row]
            if "password" in lowered:
                password_col_idx = lowered.index("password")
                header_detected = True
                expected_cols = len(row)
                continue
            expected_cols = len(row)

        if expected_cols is not None and len(row) != expected_cols:
            # Handle multi-column malformed rows cleanly by skipping and counting
            if password_col_idx >= len(row) or len(row) > max(expected_cols, 1):
                bad_lines += 1
                continue

        if password_col_idx >= len(row):
            bad_lines += 1
            continue

        pw = row[password_col_idx]
        if pw == "":
            empty_rows += 1
            continue

        passwords.append(pw)
        if len(passwords) >= MAX_AUDIT_ROWS:
            break

    meta = {
        "encoding_used": encoding_used,
        "header_detected": header_detected,
        "bad_lines_skipped": bad_lines,
        "empty_rows_skipped": empty_rows,
        "capped_at_max_rows": len(passwords) >= MAX_AUDIT_ROWS,
    }
    return passwords, meta


def _build_audit_csv(rows: list[dict[str, Any]]) -> str:
    """Serialize masked audit results to CSV string strictly in memory."""
    buf = io.StringIO()
    writer = csv.writer(buf)
    writer.writerow(
        [
            "row_number",
            "masked_password",
            "predicted_strength",
            "prob_weak",
            "prob_medium",
            "prob_strong",
            "length",
            "uppercase",
            "lowercase",
            "digit",
            "special",
            "char_classes",
            "shannon_entropy_bits",
            "top_tip",
        ]
    )
    for r in rows:
        writer.writerow(
            [
                r["row_number"],
                r["masked_password"],
                r["strength"],
                f"{r['probabilities']['Weak']:.4f}",
                f"{r['probabilities']['Medium']:.4f}",
                f"{r['probabilities']['Strong']:.4f}",
                r["features"]["length"],
                r["features"]["uppercase"],
                r["features"]["lowercase"],
                r["features"]["digit"],
                r["features"]["special"],
                r["char_class_count"],
                f"{r['shannon_entropy_bits']:.2f}",
                r["tips"][0] if r["tips"] else "",
            ]
        )
    return buf.getvalue()


@app.after_request
def _add_privacy_headers(response: Response) -> Response:
    response.headers["Cache-Control"] = "no-store, no-cache, must-revalidate, max-age=0"
    response.headers["Pragma"] = "no-cache"
    response.headers["X-Content-Type-Options"] = "nosniff"
    response.headers["X-Frame-Options"] = "DENY"
    response.headers["Referrer-Policy"] = "no-referrer"
    return response


@app.errorhandler(413)
def _handle_too_large(_err: Any) -> tuple[Response, int]:
    return jsonify({"error": "Uploaded file exceeds the 5 MB limit."}), 413


@app.errorhandler(500)
def _handle_server_error(_err: Any) -> tuple[Response, int]:
    return jsonify({"error": "Internal processing error."}), 500


@app.get("/")
def index() -> str:
    available_models = [
        {"key": k, "name": v["model_name"]}
        for k, v in MODELS.items()
    ]
    return render_template(
        "index.html",
        models=available_models,
        default_model=DEFAULT_MODEL_KEY,
        max_rows=MAX_AUDIT_ROWS,
    )


@app.get("/health")
def health() -> Response:
    return jsonify(
        {
            "status": "ok",
            "models_loaded": sorted(MODELS.keys()),
            "default_model": DEFAULT_MODEL_KEY,
        }
    )


@app.get("/sample-csv")
def download_sample_csv() -> Response:
    if not SAMPLE_CSV_PATH.exists():
        return jsonify({"error": "sample_batch.csv not found."}), 404
    return send_file(
        SAMPLE_CSV_PATH,
        mimetype="text/csv",
        as_attachment=True,
        download_name="sample_batch.csv",
    )


@app.post("/api/predict")
def api_predict() -> tuple[Response, int] | Response:
    payload = request.get_json(silent=True) or {}
    candidate = payload.get("password", "")
    model_key = str(payload.get("model", DEFAULT_MODEL_KEY)).strip().lower()

    if not isinstance(candidate, str) or candidate == "":
        return jsonify({"error": "Please enter a non-empty password."}), 400
    if len(candidate) > 1024:
        return jsonify({"error": "Input length exceeds maximum supported limit (1024 characters)."}), 400

    result = evaluate_password(candidate, model_key)
    del candidate  # discard immediately
    return jsonify(result)


@app.post("/api/audit")
def api_audit() -> tuple[Response, int] | Response:
    uploaded = request.files.get("file")
    model_key = str(request.form.get("model", DEFAULT_MODEL_KEY)).strip().lower()
    want_csv = request.args.get("format", "").strip().lower() == "csv"

    if uploaded is None or not uploaded.filename:
        return jsonify({"error": "Please choose a CSV file to audit."}), 400
    if not uploaded.filename.lower().endswith(".csv"):
        return jsonify({"error": "Only .csv files are supported."}), 400

    raw_bytes = uploaded.read()
    if not raw_bytes:
        return jsonify({"error": "Uploaded CSV file is empty."}), 400

    passwords, parse_meta = _parse_batch_csv(raw_bytes)
    del raw_bytes

    if not passwords:
        return jsonify({"error": "No valid password rows found in the uploaded CSV."}), 400

    counts = {"Weak": 0, "Medium": 0, "Strong": 0}
    audit_rows: list[dict[str, Any]] = []

    for idx, pw in enumerate(passwords, start=1):
        res = evaluate_password(pw, model_key)
        masked = mask_password(pw)
        counts[res["strength"]] += 1
        audit_rows.append(
            {
                "row_number": idx,
                "masked_password": masked,
                "strength": res["strength"],
                "probabilities": res["probabilities"],
                "features": res["features"],
                "char_class_count": res["char_class_count"],
                "shannon_entropy_bits": res["shannon_entropy_bits"],
                "tips": res["tips"],
            }
        )
    del passwords

    csv_text = _build_audit_csv(audit_rows)

    if want_csv:
        return Response(
            csv_text,
            mimetype="text/csv; charset=utf-8",
            headers={
                "Content-Disposition": 'attachment; filename="password_audit_results.csv"',
            },
        )

    total = len(audit_rows)
    bundle = MODELS.get(model_key) or MODELS[DEFAULT_MODEL_KEY]
    summary = {
        "total_audited": total,
        "counts": counts,
        "percentages": {k: round((v / total) * 100.0, 2) for k, v in counts.items()},
        "encoding_used": parse_meta["encoding_used"],
        "header_detected": parse_meta["header_detected"],
        "bad_lines_skipped": parse_meta["bad_lines_skipped"],
        "empty_rows_skipped": parse_meta["empty_rows_skipped"],
        "capped_at_max_rows": parse_meta["capped_at_max_rows"],
        "model_name": bundle["model_name"],
        "preview_truncated": total > MAX_PREVIEW_ROWS,
    }

    return jsonify(
        {
            "summary": summary,
            "rows": audit_rows[:MAX_PREVIEW_ROWS],
            "csv_content": csv_text,
            "download_filename": "password_audit_results.csv",
        }
    )


if __name__ == "__main__":
    import os

    port = int(os.environ.get("PORT", "5085"))
    # Bind to localhost only, debug disabled so no payload/traceback leaks occur
    print(f"Starting Password Strength Classification Flask app on http://127.0.0.1:{port}")
    print(f"Loaded models: {list(MODELS.keys())} (default={DEFAULT_MODEL_KEY})")
    app.run(host="127.0.0.1", port=port, debug=False, use_reloader=False)
