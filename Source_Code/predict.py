"""Privacy-safe CLI predictor for Password Strength Classification (AI-ML-085).

Reads password via masked prompt (getpass) or --stdin and NEVER echoes or logs it.
"""

from __future__ import annotations

import argparse
import getpass
import sys
from pathlib import Path

import joblib
import numpy as np

SOURCE_DIR = Path(__file__).resolve().parent
if str(SOURCE_DIR) not in sys.path:
    sys.path.insert(0, str(SOURCE_DIR))

from config import CORE_FEATURES, MODEL_DIR
from features import extract_single_password_features


def main() -> None:
    parser = argparse.ArgumentParser(description="Classify password strength without displaying the password.")
    parser.add_argument(
        "--stdin",
        action="store_true",
        help="Read password from stdin (one line) instead of interactive masked prompt.",
    )
    parser.add_argument(
        "--model",
        type=Path,
        default=MODEL_DIR / "best_model.joblib",
        help="Path to saved joblib model bundle.",
    )
    args = parser.parse_args()

    if not args.model.exists():
        print(f"Model not found at {args.model}. Run Source_Code/main.py first.", file=sys.stderr)
        sys.exit(1)

    bundle = joblib.load(args.model)
    model = bundle["model"]
    model_name = bundle["model_name"]
    feature_cols = bundle["feature_columns"]
    label_map = bundle["label_map"]

    if args.stdin:
        candidate = sys.stdin.readline().rstrip("\r\n")
    else:
        candidate = getpass.getpass("Enter password to evaluate (input hidden): ")

    if not candidate:
        print("No input provided.", file=sys.stderr)
        sys.exit(1)

    feats = extract_single_password_features(candidate)
    del candidate  # immediately discard raw string reference

    vec = np.array([[feats[c] for c in feature_cols]], dtype=np.float32)
    pred_id = int(model.predict(vec)[0])
    pred_label = label_map[pred_id]

    print(f"Model: {model_name}")
    print(f"Predicted Strength: {pred_label} (class {pred_id})")
    if hasattr(model, "predict_proba"):
        probs = model.predict_proba(vec)[0]
        prob_str = ", ".join(f"{label_map[i]}={probs[i]*100:.2f}%" for i in range(len(probs)))
        print(f"Class Probabilities: {prob_str}")
    print("Core Features:", ", ".join(f"{k}={feats[k]}" for k in CORE_FEATURES))


if __name__ == "__main__":
    main()
