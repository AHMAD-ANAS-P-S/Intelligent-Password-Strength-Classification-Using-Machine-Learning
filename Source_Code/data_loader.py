"""Safe CSV loader with encoding fallback, bad-line counting, and cleaning.

Privacy invariant: actual password values are never printed, logged, or saved.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd

from config import DATA_PATH, ENCODINGS_TO_TRY, LABEL_MAP


def load_raw_dataset(
    data_path: Path = DATA_PATH,
    encodings: tuple[str, ...] = ENCODINGS_TO_TRY,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Load CSV trying each encoding in order, skipping and counting bad lines."""
    if not data_path.exists():
        raise FileNotFoundError(f"Dataset not found: {data_path}")

    attempts: list[dict[str, Any]] = []
    chosen_encoding: str | None = None
    bad_line_count = 0
    df: pd.DataFrame | None = None

    for enc in encodings:
        bad_line_count = 0

        def _skip_bad_line(_bad_line: list[str]) -> None:
            nonlocal bad_line_count
            bad_line_count += 1
            return None

        try:
            df = pd.read_csv(
                data_path,
                encoding=enc,
                engine="python",
                on_bad_lines=_skip_bad_line,
                dtype={"password": "string", "strength": "string"},
            )
            chosen_encoding = enc
            attempts.append({"encoding": enc, "status": "success", "bad_lines": bad_line_count})
            break
        except UnicodeDecodeError as exc:
            attempts.append({"encoding": enc, "status": f"failed: {type(exc).__name__}"})

    if df is None or chosen_encoding is None:
        raise UnicodeDecodeError(
            "multiple",
            b"",
            0,
            0,
            f"Unable to decode {data_path} using encodings: {encodings}",
        )

    expected_cols = {"password", "strength"}
    missing = expected_cols - set(df.columns)
    if missing:
        raise ValueError(f"Missing expected columns in {data_path}: {sorted(missing)}")

    # Count physical lines (header + data) safely without inspecting content
    with data_path.open("r", encoding=chosen_encoding, newline="") as fh:
        total_file_lines = sum(1 for _ in fh)

    stats: dict[str, Any] = {
        "file_path": str(data_path),
        "file_size_bytes": data_path.stat().st_size,
        "encoding_attempts": attempts,
        "encoding_used": chosen_encoding,
        "total_file_lines_incl_header": total_file_lines,
        "rows_parsed": int(len(df)),
        "bad_lines_skipped": int(bad_line_count),
    }
    return df[["password", "strength"]].copy(), stats


def clean_dataset(
    raw_df: pd.DataFrame,
    load_stats: dict[str, Any],
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Map labels (0=Weak, 1=Medium, 2=Strong), drop nulls, invalid labels, and duplicates."""
    df = raw_df.copy()

    null_password_count = int(df["password"].isna().sum())
    null_strength_count = int(df["strength"].isna().sum())
    any_null_mask = df["password"].isna() | df["strength"].isna()
    null_rows_dropped = int(any_null_mask.sum())
    df = df.loc[~any_null_mask].copy()

    # Drop blank/empty passwords if any exist after NA parsing
    empty_password_mask = df["password"].astype(str).str.len() == 0
    empty_password_rows_dropped = int(empty_password_mask.sum())
    df = df.loc[~empty_password_mask].copy()

    # Coerce strength to integer 0, 1, 2
    strength_num = pd.to_numeric(df["strength"].astype(str).str.strip(), errors="coerce")
    valid_label_mask = strength_num.isin(list(LABEL_MAP.keys()))
    invalid_label_rows_dropped = int((~valid_label_mask).sum())
    df = df.loc[valid_label_mask].copy()
    df["strength"] = strength_num.loc[valid_label_mask].astype(int)

    # Drop exact duplicate (password, strength) rows
    before_exact_dups = len(df)
    df = df.drop_duplicates(subset=["password", "strength"], keep="first")
    exact_duplicate_rows_dropped = int(before_exact_dups - len(df))

    # Drop any remaining duplicate passwords with conflicting labels
    before_pw_dups = len(df)
    dup_pw_mask = df.duplicated(subset=["password"], keep=False)
    conflicting_password_rows = int(dup_pw_mask.sum())
    if conflicting_password_rows > 0:
        df = df.drop_duplicates(subset=["password"], keep=False)
    conflicting_password_rows_dropped = int(before_pw_dups - len(df))

    # Map numeric targets to human-readable strength labels
    df["strength_label"] = df["strength"].map(LABEL_MAP)

    # Reset index cleanly
    df = df.reset_index(drop=True)

    # Record class distribution (real counts)
    class_counts = {
        LABEL_MAP[k]: int((df["strength"] == k).sum())
        for k in sorted(LABEL_MAP.keys())
    }
    total_clean = int(len(df))
    class_percentages = {
        lbl: round((cnt / total_clean) * 100.0, 2) if total_clean else 0.0
        for lbl, cnt in class_counts.items()
    }

    stats = dict(load_stats)
    stats.update(
        {
            "null_password_values": null_password_count,
            "null_strength_values": null_strength_count,
            "null_rows_dropped": null_rows_dropped,
            "empty_password_rows_dropped": empty_password_rows_dropped,
            "invalid_label_rows_dropped": invalid_label_rows_dropped,
            "exact_duplicate_rows_dropped": exact_duplicate_rows_dropped,
            "conflicting_password_rows_dropped": conflicting_password_rows_dropped,
            "total_duplicates_dropped": exact_duplicate_rows_dropped + conflicting_password_rows_dropped,
            "final_clean_rows": total_clean,
            "class_counts": class_counts,
            "class_percentages": class_percentages,
        }
    )
    return df, stats
