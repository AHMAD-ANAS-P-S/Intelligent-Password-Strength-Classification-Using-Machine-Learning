"""Main end-to-end pipeline for Password Strength Classification (AI-ML-085).

Privacy invariant: actual password values are NEVER printed, logged, plotted, or saved.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

# Ensure local modules resolve cleanly when run from any working directory
SOURCE_DIR = Path(__file__).resolve().parent
if str(SOURCE_DIR) not in sys.path:
    sys.path.insert(0, str(SOURCE_DIR))

from config import CORE_FEATURES, DATA_PATH, EDA_DIR, LABEL_ORDER, MODEL_DIR, OUTPUT_DIR
from data_loader import clean_dataset, load_raw_dataset
from eda import run_eda
from features import extract_features_dataframe
from modeling import train_and_evaluate


def _write_markdown_report(summary: dict[str, Any], path: Path) -> None:
    ds = summary["dataset"]
    fs = summary["features"]
    eda = summary["eda"]
    md = summary["modeling"]
    best = md["best_model_metrics"]

    lines = [
        "# Password Strength Classification (AI-ML-085) — Summary Report",
        "",
        "> **Privacy Notice:** No actual password values are printed, logged, plotted, or saved anywhere in this project.",
        "",
        "## 1. Data Loading & Cleaning Summary",
        "",
        "| Metric | Value |",
        "| --- | ---: |",
        f"| Encoding Used | `{ds['encoding_used']}` |",
        f"| File Size (bytes) | {ds['file_size_bytes']:,} |",
        f"| Total Lines (incl. header) | {ds['total_file_lines_incl_header']:,} |",
        f"| Bad Lines Skipped | {ds['bad_lines_skipped']:,} |",
        f"| Rows Parsed | {ds['rows_parsed']:,} |",
        f"| Null Password Values | {ds['null_password_values']:,} |",
        f"| Null Strength Values | {ds['null_strength_values']:,} |",
        f"| Null Rows Dropped | {ds['null_rows_dropped']:,} |",
        f"| Empty Password Rows Dropped | {ds['empty_password_rows_dropped']:,} |",
        f"| Invalid Label Rows Dropped | {ds['invalid_label_rows_dropped']:,} |",
        f"| Exact Duplicate Rows Dropped | {ds['exact_duplicate_rows_dropped']:,} |",
        f"| Conflicting Password Rows Dropped | {ds['conflicting_password_rows_dropped']:,} |",
        f"| **Final Clean Rows** | **{ds['final_clean_rows']:,}** |",
        "",
        "### Class Distribution (0=Weak, 1=Medium, 2=Strong)",
        "",
        "| Class | Count | Share (%) |",
        "| --- | ---: | ---: |",
    ]
    for lbl in LABEL_ORDER:
        lines.append(f"| {lbl} | {ds['class_counts'][lbl]:,} | {ds['class_percentages'][lbl]:.2f}% |")

    lines.extend(
        [
            "",
            "## 2. Feature Extraction Overview",
            "",
            f"- **Core 5 Features:** `{', '.join(CORE_FEATURES)}`",
            f"- **Total Enriched Features:** {len(fs['enriched_features'])}",
            f"- **Length Range:** min={fs['length_summary']['min']}, median={fs['length_summary']['median']:.0f}, "
            f"mean={fs['length_summary']['mean']:.2f}, p95={fs['length_summary']['p95']:.0f}, "
            f"p99={fs['length_summary']['p99']:.0f}, max={fs['length_summary']['max']}",
            f"- **Passwords > 30 chars:** {eda['passwords_length_gt_30']:,}",
            f"- **Passwords containing special chars:** {eda['passwords_with_special']:,}",
            f"- **Passwords containing digits:** {eda['passwords_with_digit']:,}",
            f"- **Passwords containing uppercase:** {eda['passwords_with_upper']:,}",
            f"- **Passwords containing lowercase:** {eda['passwords_with_lower']:,}",
            f"- **Non-ASCII rows:** {fs['non_ascii_rows']:,} | **Whitespace rows:** {fs['whitespace_rows']:,} | **Control-char rows:** {fs['control_char_rows']:,}",
            "",
            "### Mean Core Feature Values by Class",
            "",
            "| Class | Length | Special | Digit | Uppercase | Lowercase | Shannon Entropy | Active Classes |",
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for lbl in LABEL_ORDER:
        sc = eda["stats_by_class"][lbl]
        lines.append(
            f"| {lbl} | {sc['length']['mean']:.2f} | {sc['special']['mean']:.2f} | "
            f"{sc['digit']['mean']:.2f} | {sc['uppercase']['mean']:.2f} | "
            f"{sc['lowercase']['mean']:.2f} | {sc['shannon_entropy']['mean']:.2f} | "
            f"{sc['char_class_count']['mean']:.2f} |"
        )

    lines.extend(
        [
            "",
            "## 3. Model Comparison (Stratified 80/20 Split, StandardScaler + OneVsRestClassifier, `class_weight=\"balanced\"`)",
            "",
            f"- Train Rows: **{md['split']['train_rows']:,}** | Test Rows: **{md['split']['test_rows']:,}** (`random_state={md['split']['random_state']}`)",
            f"- Best Model (saved with `joblib compress=3`): **{md['best_model_name']}**",
            "",
            "| Model | Accuracy | Macro P | Macro R | Macro F1 | ROC-AUC (OvR) | 3-Fold CV F1 (Mean ± Std) | Train LL | Test LL |",
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for r in md["all_models"]:
        cv = r["cv_3fold"]
        lines.append(
            f"| {r['model_name']} | {r['accuracy']*100:.2f}% | "
            f"{r['macro_precision']*100:.2f}% | {r['macro_recall']*100:.2f}% | "
            f"{r['macro_f1']*100:.2f}% | {r['roc_auc_ovr_macro']:.6f} | "
            f"{cv['cv_macro_f1_mean']*100:.2f}% ± {cv['cv_macro_f1_std']*100:.2f}% | "
            f"{r['train_log_loss']:.5f} | {r['test_log_loss']:.5f} |"
        )

    lines.extend(
        [
            "",
            f"### Best Model Per-Class Metrics ({best['model_name']})",
            "",
            "| Class | Precision | Recall | F1-Score | ROC-AUC (OvR) | Support |",
            "| --- | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for lbl in LABEL_ORDER:
        m = best["per_class_metrics"][lbl]
        lines.append(
            f"| {lbl} | {m['precision']*100:.2f}% | {m['recall']*100:.2f}% | "
            f"{m['f1_score']*100:.2f}% | {m['roc_auc_ovr']:.6f} | {m['support']:,} |"
        )

    lines.extend(
        [
            "",
            "### Why Scores Are Near 100%",
            "",
            md["score_explanation"]["explanation"],
        ]
    )

    lines.extend(
        [
            "",
            "## 4. Generated EDA Charts (9 Charts)",
            "",
        ]
    )
    for chart_path in summary["eda_charts"]:
        lines.append(f"- `{Path(chart_path).name}`")

    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    EDA_DIR.mkdir(parents=True, exist_ok=True)
    MODEL_DIR.mkdir(parents=True, exist_ok=True)

    print("=== Password Strength Classification (AI-ML-085) ===")
    print(f"Loading dataset from: {DATA_PATH}")
    raw_df, load_stats = load_raw_dataset(DATA_PATH)
    print(
        f"Encoding used: {load_stats['encoding_used']} | "
        f"Total lines (incl. header): {load_stats['total_file_lines_incl_header']:,} | "
        f"Bad lines skipped: {load_stats['bad_lines_skipped']:,} | "
        f"Rows parsed: {load_stats['rows_parsed']:,}"
    )

    clean_df, data_stats = clean_dataset(raw_df, load_stats)
    del raw_df
    print(
        f"Null rows dropped: {data_stats['null_rows_dropped']:,} "
        f"(password={data_stats['null_password_values']:,}, strength={data_stats['null_strength_values']:,}) | "
        f"Empty dropped: {data_stats['empty_password_rows_dropped']:,} | "
        f"Invalid labels dropped: {data_stats['invalid_label_rows_dropped']:,} | "
        f"Duplicates dropped: {data_stats['total_duplicates_dropped']:,} | "
        f"Clean rows: {data_stats['final_clean_rows']:,}"
    )
    print("Class counts:", data_stats["class_counts"])
    print("Class percentages:", data_stats["class_percentages"])

    print("Extracting core & structural features (dropping raw passwords immediately)...")
    feat_df, feature_stats = extract_features_dataframe(clean_df)
    del clean_df
    assert "password" not in feat_df.columns, "Raw password column must be dropped!"

    # Save anonymized feature summary CSV (never passwords!)
    features_path = OUTPUT_DIR / "feature_dataset_anonymized.csv"
    feat_df.to_csv(features_path, index=False)
    print(f"Saved anonymized numeric features ({len(feat_df):,} rows) -> {features_path}")

    print("Generating EDA charts (9 charts)...")
    eda_charts, eda_summary = run_eda(feat_df, EDA_DIR)
    print(f"Generated {len(eda_charts)} EDA charts in {EDA_DIR}")

    print("Training and evaluating classification models...")
    modeling_results = train_and_evaluate(feat_df, MODEL_DIR)
    best = modeling_results["best_model_metrics"]
    print(
        f"Best Model: {modeling_results['best_model_name']} | "
        f"Accuracy={best['accuracy']*100:.2f}% | "
        f"Macro F1={best['macro_f1']*100:.2f}% | "
        f"Weighted F1={best['weighted_f1']*100:.2f}%"
    )

    summary = {
        "project": "Password Strength Classification (AI-ML-085)",
        "dataset": data_stats,
        "features": feature_stats,
        "eda": eda_summary,
        "eda_charts": eda_charts,
        "modeling": modeling_results,
    }

    summary_json = OUTPUT_DIR / "summary_report.json"
    summary_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    summary_md = OUTPUT_DIR / "summary_report.md"
    _write_markdown_report(summary, summary_md)
    print(f"Saved summary reports -> {summary_json} and {summary_md}")
    print("Pipeline completed successfully (zero raw passwords printed or plotted).")


if __name__ == "__main__":
    main()
