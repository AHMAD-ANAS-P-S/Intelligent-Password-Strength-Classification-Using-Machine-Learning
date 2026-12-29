"""Password feature extraction (core + derived structural features).

Privacy invariant: never prints, logs, or returns actual password strings.
"""

from __future__ import annotations

import math
from collections import Counter
from typing import Any

import numpy as np
import pandas as pd

from config import CORE_FEATURES, ENRICHED_FEATURES


def extract_single_password_features(password: str) -> dict[str, float | int]:
    """Compute core and derived structural features for a single password."""
    length = len(password)
    if length == 0:
        return {name: 0 for name in ENRICHED_FEATURES}

    upper = 0
    lower = 0
    digit = 0
    special = 0
    max_repeat = 1
    current_repeat = 1
    prev_char = ""
    prev_is_digit: bool | None = None
    digit_transitions = 0

    for ch in password:
        is_d = ch.isdigit()
        if ch.isupper():
            upper += 1
        elif ch.islower():
            lower += 1
        elif is_d:
            digit += 1
        elif not ch.isalnum():
            special += 1

        if ch == prev_char:
            current_repeat += 1
            if current_repeat > max_repeat:
                max_repeat = current_repeat
        else:
            current_repeat = 1
            prev_char = ch

        if prev_is_digit is not None and is_d != prev_is_digit:
            digit_transitions += 1
        prev_is_digit = is_d

    char_counts = Counter(password)
    unique_chars = len(char_counts)
    entropy = 0.0
    for count in char_counts.values():
        p = count / length
        entropy -= p * math.log2(p)

    has_upper = int(upper > 0)
    has_lower = int(lower > 0)
    has_digit = int(digit > 0)
    has_special = int(special > 0)

    return {
        "length": length,
        "special": special,
        "digit": digit,
        "uppercase": upper,
        "lowercase": lower,
        "char_class_count": has_upper + has_lower + has_digit + has_special,
        "unique_chars": unique_chars,
        "unique_ratio": unique_chars / length,
        "shannon_entropy": entropy,
        "total_entropy_bits": entropy * length,
        "digit_ratio": digit / length,
        "special_ratio": special / length,
        "upper_ratio": upper / length,
        "lower_ratio": lower / length,
        "has_upper": has_upper,
        "has_lower": has_lower,
        "has_digit": has_digit,
        "has_special": has_special,
        "max_repeat_run": max_repeat,
        "digit_transitions": digit_transitions,
    }


def extract_features_dataframe(df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Extract features from cleaned DataFrame and drop the raw password column.

    Returns a DataFrame containing only numeric features, `strength`, and `strength_label`.
    """
    passwords = df["password"].astype(str).tolist()
    n = len(passwords)

    # Pre-allocate arrays for speed on ~670k rows
    length = np.empty(n, dtype=np.int32)
    special = np.empty(n, dtype=np.int32)
    digit = np.empty(n, dtype=np.int32)
    uppercase = np.empty(n, dtype=np.int32)
    lowercase = np.empty(n, dtype=np.int32)
    unique_chars = np.empty(n, dtype=np.int32)
    shannon_entropy = np.empty(n, dtype=np.float32)
    max_repeat_run = np.empty(n, dtype=np.int32)
    digit_transitions = np.empty(n, dtype=np.int32)

    non_ascii_rows = 0
    whitespace_rows = 0
    control_char_rows = 0
    other_alnum_chars = 0

    for i, pw in enumerate(passwords):
        ln = len(pw)
        u = 0
        lo = 0
        d = 0
        sp = 0
        max_r = 1
        cur_r = 1
        prev_c = ""
        prev_d: bool | None = None
        d_trans = 0
        has_non_ascii = False
        has_ws = False
        has_ctrl = False

        for ch in pw:
            code = ord(ch)
            if code > 127:
                has_non_ascii = True
            if code < 32:
                has_ctrl = True
            if ch.isspace():
                has_ws = True

            is_d = ch.isdigit()
            if ch.isupper():
                u += 1
            elif ch.islower():
                lo += 1
            elif is_d:
                d += 1
            elif not ch.isalnum():
                sp += 1
            else:
                other_alnum_chars += 1

            if ch == prev_c:
                cur_r += 1
                if cur_r > max_r:
                    max_r = cur_r
            else:
                cur_r = 1
                prev_c = ch

            if prev_d is not None and is_d != prev_d:
                d_trans += 1
            prev_d = is_d

        if has_non_ascii:
            non_ascii_rows += 1
        if has_ws:
            whitespace_rows += 1
        if has_ctrl:
            control_char_rows += 1

        counts = Counter(pw)
        ent = 0.0
        for c in counts.values():
            p = c / ln
            ent -= p * math.log2(p)

        length[i] = ln
        special[i] = sp
        digit[i] = d
        uppercase[i] = u
        lowercase[i] = lo
        unique_chars[i] = len(counts)
        shannon_entropy[i] = ent
        max_repeat_run[i] = max_r
        digit_transitions[i] = d_trans

    has_upper = (uppercase > 0).astype(np.int8)
    has_lower = (lowercase > 0).astype(np.int8)
    has_digit = (digit > 0).astype(np.int8)
    has_special = (special > 0).astype(np.int8)
    char_class_count = (has_upper + has_lower + has_digit + has_special).astype(np.int8)

    len_f = length.astype(np.float32)

    feat_df = pd.DataFrame(
        {
            "length": length,
            "special": special,
            "digit": digit,
            "uppercase": uppercase,
            "lowercase": lowercase,
            "char_class_count": char_class_count,
            "unique_chars": unique_chars,
            "unique_ratio": (unique_chars / len_f).astype(np.float32),
            "shannon_entropy": shannon_entropy,
            "total_entropy_bits": (shannon_entropy * len_f).astype(np.float32),
            "digit_ratio": (digit / len_f).astype(np.float32),
            "special_ratio": (special / len_f).astype(np.float32),
            "upper_ratio": (uppercase / len_f).astype(np.float32),
            "lower_ratio": (lowercase / len_f).astype(np.float32),
            "has_upper": has_upper,
            "has_lower": has_lower,
            "has_digit": has_digit,
            "has_special": has_special,
            "max_repeat_run": max_repeat_run,
            "digit_transitions": digit_transitions,
            "strength": df["strength"].astype(np.int8).to_numpy(),
            "strength_label": df["strength_label"].to_numpy(),
        }
    )

    feature_stats: dict[str, Any] = {
        "core_features": CORE_FEATURES,
        "enriched_features": ENRICHED_FEATURES,
        "non_ascii_rows": int(non_ascii_rows),
        "whitespace_rows": int(whitespace_rows),
        "control_char_rows": int(control_char_rows),
        "other_alnum_chars_total": int(other_alnum_chars),
        "length_summary": {
            "min": int(length.min()),
            "p25": float(np.percentile(length, 25)),
            "median": float(np.median(length)),
            "mean": round(float(length.mean()), 4),
            "p75": float(np.percentile(length, 75)),
            "p95": float(np.percentile(length, 95)),
            "p99": float(np.percentile(length, 99)),
            "max": int(length.max()),
        },
    }
    return feat_df, feature_stats
