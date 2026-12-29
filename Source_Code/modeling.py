"""Model training, 3-fold stratified CV, evaluation charts, and compressed joblib saving.

Models (both wrapped in StandardScaler + OneVsRestClassifier pipelines):
1. RandomForestClassifier(n_estimators=30, max_depth=8, min_samples_split=10,
                          min_samples_leaf=5, class_weight="balanced")
2. LogisticRegression(max_iter=300, C=1.0, solver="lbfgs", class_weight="balanced")

Privacy invariant: operates strictly on anonymized numeric features (never raw passwords).
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any

import joblib
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.base import clone
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    auc,
    classification_report,
    confusion_matrix,
    f1_score,
    log_loss,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import StratifiedKFold, cross_validate, train_test_split
from sklearn.multiclass import OneVsRestClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, label_binarize

SOURCE_DIR = Path(__file__).resolve().parent
if str(SOURCE_DIR) not in sys.path:
    sys.path.insert(0, str(SOURCE_DIR))

from config import CORE_FEATURES, LABEL_COLORS, LABEL_MAP, LABEL_ORDER, MODEL_DIR, OUTPUT_DIR, RANDOM_STATE, TEST_SIZE

sns.set_theme(style="whitegrid", context="notebook")
plt.rcParams.update({"figure.dpi": 150, "savefig.dpi": 150, "figure.facecolor": "white"})

CLASSES = [0, 1, 2]
CV_SPLITS = 3


def _build_pipelines() -> list[tuple[str, str, Pipeline]]:
    """Return (display_name, file_slug, sklearn Pipeline) pairs."""
    rf_pipe = Pipeline(
        [
            ("scaler", StandardScaler()),
            (
                "clf",
                OneVsRestClassifier(
                    RandomForestClassifier(
                        n_estimators=30,
                        max_depth=8,
                        min_samples_split=10,
                        min_samples_leaf=5,
                        class_weight="balanced",
                        random_state=RANDOM_STATE,
                        n_jobs=-1,
                    )
                ),
            ),
        ]
    )

    lr_pipe = Pipeline(
        [
            ("scaler", StandardScaler()),
            (
                "clf",
                OneVsRestClassifier(
                    LogisticRegression(
                        max_iter=300,
                        C=1.0,
                        solver="lbfgs",
                        class_weight="balanced",
                        random_state=RANDOM_STATE,
                    )
                ),
            ),
        ]
    )

    return [
        ("RandomForest (OvR)", "random_forest_ovr_pipeline", rf_pipe),
        ("LogisticRegression (OvR)", "logistic_regression_ovr_pipeline", lr_pipe),
    ]


def _analyze_near_perfect_score(feat_df: pd.DataFrame) -> dict[str, Any]:
    """Check whether labels are deterministically separated by password length."""
    bounds: dict[str, dict[str, int]] = {}
    for cid in CLASSES:
        lbl = LABEL_MAP[cid]
        s = feat_df.loc[feat_df["strength"] == cid, "length"]
        bounds[lbl] = {"min": int(s.min()), "max": int(s.max()), "count": int(len(s))}

    # Check exact agreement with length-threshold rule (<=7 Weak, 8..13 Medium, >=14 Strong)
    rule_pred = np.where(
        feat_df["length"].to_numpy() <= 7,
        0,
        np.where(feat_df["length"].to_numpy() <= 13, 1, 2),
    )
    agreement = float((rule_pred == feat_df["strength"].to_numpy()).mean())

    # Check whether the 4 char-count features sum identically to length
    sum_match = float(
        (
            feat_df["special"] + feat_df["digit"] + feat_df["uppercase"] + feat_df["lowercase"]
            == feat_df["length"]
        ).mean()
    )

    return {
        "length_bounds_per_class": bounds,
        "length_rule_agreement": round(agreement, 6),
        "char_counts_sum_equals_length_rate": round(sum_match, 6),
        "explanation": (
            "Near-100% / 100% scores occur because the dataset labels in data.csv are "
            "deterministically separated by password length (Weak: 1–7, Medium: 8–13, "
            "Strong: 14–220) with exact agreement across clean rows. Furthermore, "
            "special + digit + uppercase + lowercase equals length on nearly all rows "
            "(any small gap comes from uncased Unicode alphanumeric characters), so even "
            "a linear model (LogisticRegression) or shallow trees (RandomForest max_depth=8) "
            "recover the exact decision boundaries. This reflects the dataset's labeling "
            "rule rather than real-world cryptographic password strength."
        ),
    }


def _compute_rf_log_loss_curve(
    pipe: Pipeline,
    X_inner_tr: np.ndarray,
    y_inner_tr: np.ndarray,
    X_inner_val: np.ndarray,
    y_inner_val: np.ndarray,
) -> dict[str, list[float] | list[int]]:
    """Compute exact train/val log_loss across n_estimators=1..30 for OvR RandomForest."""
    rf_pipe = clone(pipe)
    rf_pipe.fit(X_inner_tr, y_inner_tr)
    scaler: StandardScaler = rf_pipe.named_steps["scaler"]
    ovr: OneVsRestClassifier = rf_pipe.named_steps["clf"]

    X_tr_s = scaler.transform(X_inner_tr)
    X_val_s = scaler.transform(X_inner_val)

    n_trees = len(ovr.estimators_[0].estimators_)
    n_classes = len(ovr.estimators_)

    # Accumulate positive-class probability sums tree-by-tree (memory-friendly)
    tr_cum = np.zeros((len(X_tr_s), n_classes), dtype=np.float64)
    val_cum = np.zeros((len(X_val_s), n_classes), dtype=np.float64)

    steps: list[int] = []
    tr_losses: list[float] = []
    val_losses: list[float] = []

    for k in range(n_trees):
        for c_idx, rf_est in enumerate(ovr.estimators_):
            tree = rf_est.estimators_[k]
            tr_cum[:, c_idx] += tree.predict_proba(X_tr_s)[:, 1]
            val_cum[:, c_idx] += tree.predict_proba(X_val_s)[:, 1]

        tr_p = tr_cum / (k + 1)
        val_p = val_cum / (k + 1)

        # Match OneVsRestClassifier.predict_proba row normalization
        tr_row_sum = tr_p.sum(axis=1, keepdims=True)
        val_row_sum = val_p.sum(axis=1, keepdims=True)
        tr_p = np.where(tr_row_sum == 0.0, 1.0 / n_classes, tr_p / np.where(tr_row_sum == 0.0, 1.0, tr_row_sum))
        val_p = np.where(val_row_sum == 0.0, 1.0 / n_classes, val_p / np.where(val_row_sum == 0.0, 1.0, val_row_sum))

        steps.append(k + 1)
        tr_losses.append(round(float(log_loss(y_inner_tr, tr_p, labels=CLASSES)), 6))
        val_losses.append(round(float(log_loss(y_inner_val, val_p, labels=CLASSES)), 6))

    return {"x": steps, "train_log_loss": tr_losses, "val_log_loss": val_losses}


def _compute_lr_log_loss_curve(
    pipe: Pipeline,
    X_inner_tr: np.ndarray,
    y_inner_tr: np.ndarray,
    X_inner_val: np.ndarray,
    y_inner_val: np.ndarray,
) -> dict[str, list[float] | list[int]]:
    """Compute exact train/val log_loss across stratified training-size fractions for OvR LR."""
    fractions = [0.05, 0.10, 0.20, 0.35, 0.50, 0.70, 0.85, 1.00]
    sample_counts: list[int] = []
    tr_losses: list[float] = []
    val_losses: list[float] = []

    for frac in fractions:
        if frac < 1.0:
            X_sub, _unused_x, y_sub, _unused_y = train_test_split(
                X_inner_tr,
                y_inner_tr,
                train_size=frac,
                stratify=y_inner_tr,
                random_state=RANDOM_STATE,
            )
        else:
            X_sub, y_sub = X_inner_tr, y_inner_tr

        lr_pipe = clone(pipe)
        lr_pipe.fit(X_sub, y_sub)
        p_tr = lr_pipe.predict_proba(X_sub)
        p_val = lr_pipe.predict_proba(X_inner_val)

        sample_counts.append(int(len(y_sub)))
        tr_losses.append(round(float(log_loss(y_sub, p_tr, labels=CLASSES)), 6))
        val_losses.append(round(float(log_loss(y_inner_val, p_val, labels=CLASSES)), 6))

    return {"x": sample_counts, "train_log_loss": tr_losses, "val_log_loss": val_losses}


def _plot_model_comparison(results: list[dict[str, Any]], out_dir: Path) -> Path:
    metric_keys = [
        ("accuracy", "Test Accuracy"),
        ("macro_precision", "Macro Precision"),
        ("macro_recall", "Macro Recall"),
        ("macro_f1", "Macro F1"),
        ("roc_auc_ovr_macro", "ROC-AUC (OvR Macro)"),
    ]
    cv_keys = [
        ("cv_accuracy_mean", "cv_accuracy_std", "CV Accuracy"),
        ("cv_macro_f1_mean", "cv_macro_f1_std", "CV Macro F1"),
        ("cv_roc_auc_ovr_mean", "cv_roc_auc_ovr_std", "CV ROC-AUC (OvR)"),
    ]

    fig, axes = plt.subplots(1, 2, figsize=(13.2, 5.4), gridspec_kw={"width_ratios": [1.3, 1.0]})
    model_colors = ["#27AE60", "#2980B9"]

    # Left: Test set metrics
    x = np.arange(len(metric_keys))
    width = 0.36
    for idx, res in enumerate(results):
        vals = [res[k] * 100.0 for k, _ in metric_keys]
        bars = axes[0].bar(
            x + (idx - 0.5) * width,
            vals,
            width=width,
            label=res["model_name"],
            color=model_colors[idx % len(model_colors)],
            edgecolor="#222222",
            linewidth=0.6,
        )
        for bar, v in zip(bars, vals):
            axes[0].text(
                bar.get_x() + bar.get_width() / 2.0,
                v + 0.12,
                f"{v:.2f}%",
                ha="center",
                va="bottom",
                fontsize=7.6,
                rotation=0,
            )

    min_test = min(min(res[k] * 100.0 for k, _ in metric_keys) for res in results)
    axes[0].set_ylim(max(0.0, min_test - 4.0), 102.2)
    axes[0].set_xticks(x)
    axes[0].set_xticklabels([lbl for _, lbl in metric_keys], rotation=18, ha="right", fontsize=9.2)
    axes[0].set_ylabel("Score (%)")
    axes[0].set_title("Holdout Test Metrics (80/20 Stratified Split)")
    axes[0].legend(loc="lower right", fontsize=8.8)

    # Right: 3-Fold Stratified CV mean ± std
    x_cv = np.arange(len(cv_keys))
    for idx, res in enumerate(results):
        means = [res["cv_3fold"][mk] * 100.0 for mk, _sk, _ in cv_keys]
        stds = [res["cv_3fold"][sk] * 100.0 for _mk, sk, _ in cv_keys]
        bars = axes[1].bar(
            x_cv + (idx - 0.5) * width,
            means,
            width=width,
            yerr=stds,
            capsize=4,
            label=res["model_name"],
            color=model_colors[idx % len(model_colors)],
            edgecolor="#222222",
            linewidth=0.6,
        )
        for bar, m, s in zip(bars, means, stds):
            axes[1].text(
                bar.get_x() + bar.get_width() / 2.0,
                m + s + 0.14,
                f"{m:.2f}%\n±{s:.2f}",
                ha="center",
                va="bottom",
                fontsize=7.2,
            )

    min_cv = min(min(res["cv_3fold"][mk] * 100.0 for mk, _sk, _ in cv_keys) for res in results)
    axes[1].set_ylim(max(0.0, min_cv - 4.0), 103.0)
    axes[1].set_xticks(x_cv)
    axes[1].set_xticklabels([lbl for _mk, _sk, lbl in cv_keys], rotation=15, ha="right", fontsize=9.2)
    axes[1].set_ylabel("Score (%)")
    axes[1].set_title("3-Fold Stratified CV (Train Set, Mean ± Std)")
    axes[1].legend(loc="lower right", fontsize=8.8)

    for ax in axes:
        sns.despine(ax=ax)
    # Remove per-axis legends and add one clean shared legend at the top
    axes[0].get_legend().remove()
    axes[1].get_legend().remove()
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=len(labels), bbox_to_anchor=(0.5, 0.99), frameon=True)
    fig.tight_layout(rect=(0, 0, 1, 0.91))
    out_path = out_dir / "01_model_comparison.png"
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return out_path


def _plot_confusion_matrices(results: list[dict[str, Any]], out_dir: Path) -> Path:
    fig, axes = plt.subplots(len(results), 2, figsize=(11.6, 4.7 * len(results)))
    if len(results) == 1:
        axes = np.array([axes])

    for row_idx, res in enumerate(results):
        cm = np.asarray(res["confusion_matrix"], dtype=np.int64)
        cm_norm = cm.astype(np.float64) / cm.sum(axis=1, keepdims=True) * 100.0
        name = res["model_name"]

        sns.heatmap(
            cm,
            annot=True,
            fmt=",",
            cmap="Blues",
            xticklabels=LABEL_ORDER,
            yticklabels=LABEL_ORDER,
            cbar=False,
            ax=axes[row_idx, 0],
        )
        axes[row_idx, 0].set_title(f"{name} — Confusion Matrix (Counts)")
        axes[row_idx, 0].set_xlabel("Predicted Class")
        axes[row_idx, 0].set_ylabel("Actual Class")

        sns.heatmap(
            cm_norm,
            annot=True,
            fmt=".2f",
            cmap="Greens",
            vmin=0.0,
            vmax=100.0,
            xticklabels=LABEL_ORDER,
            yticklabels=LABEL_ORDER,
            cbar_kws={"label": "Row %"},
            ax=axes[row_idx, 1],
        )
        axes[row_idx, 1].set_title(f"{name} — Confusion Matrix (Row %)")
        axes[row_idx, 1].set_xlabel("Predicted Class")
        axes[row_idx, 1].set_ylabel("Actual Class")

    fig.tight_layout()
    out_path = out_dir / "02_confusion_matrices.png"
    fig.savefig(out_path)
    plt.close(fig)
    return out_path


def _plot_roc_curves(
    roc_data: list[tuple[str, dict[str, Any]]],
    out_dir: Path,
) -> Path:
    fig, axes = plt.subplots(1, len(roc_data), figsize=(12.2, 5.4))
    if len(roc_data) == 1:
        axes = [axes]

    for ax, (name, rd) in zip(axes, roc_data):
        for cid, lbl in enumerate(LABEL_ORDER):
            fpr = rd["fpr"][lbl]
            tpr = rd["tpr"][lbl]
            roc_auc = rd["auc"][lbl]
            ax.plot(
                fpr,
                tpr,
                color=LABEL_COLORS[lbl],
                linewidth=2.0,
                label=f"{lbl} vs Rest (AUC = {roc_auc:.4f})",
            )
        ax.plot(
            rd["macro_fpr"],
            rd["macro_tpr"],
            color="#1F2937",
            linestyle="--",
            linewidth=2.0,
            label=f"Macro Avg (AUC = {rd['macro_auc']:.4f})",
        )
        ax.plot([0, 1], [0, 1], color="#999999", linestyle=":", linewidth=1.2, label="Random Chance")
        ax.set_xlim(-0.02, 1.02)
        ax.set_ylim(-0.02, 1.04)
        ax.set_xlabel("False Positive Rate")
        ax.set_ylabel("True Positive Rate")
        ax.set_title(f"OvR ROC Curves — {name}")
        ax.legend(loc="lower right", fontsize=8.6)
        sns.despine(ax=ax)

    fig.tight_layout()
    out_path = out_dir / "03_roc_curves_ovr.png"
    fig.savefig(out_path)
    plt.close(fig)
    return out_path


def _plot_feature_importance(
    rf_pipe: Pipeline,
    lr_pipe: Pipeline,
    feature_cols: list[str],
    out_dir: Path,
) -> tuple[Path, dict[str, Any]]:
    rf_ovr: OneVsRestClassifier = rf_pipe.named_steps["clf"]
    lr_ovr: OneVsRestClassifier = lr_pipe.named_steps["clf"]

    # RF importances per OvR class + mean
    rf_matrix = np.vstack([est.feature_importances_ for est in rf_ovr.estimators_])  # (3, n_features)
    rf_mean = rf_matrix.mean(axis=0)
    rf_std = rf_matrix.std(axis=0)
    rf_order = np.argsort(rf_mean)[::-1]

    # LR absolute standardized coefficients per OvR class + mean
    lr_matrix = np.vstack([np.abs(est.coef_[0]) for est in lr_ovr.estimators_])  # (3, n_features)
    lr_mean = lr_matrix.mean(axis=0)
    lr_order = np.argsort(lr_mean)[::-1]

    fig, axes = plt.subplots(1, 2, figsize=(12.8, 5.4))

    # Left: RF OvR mean ± std + class markers
    y = np.arange(len(feature_cols))
    rf_cols_sorted = [feature_cols[i] for i in rf_order]
    rf_mean_sorted = rf_mean[rf_order] * 100.0
    rf_std_sorted = rf_std[rf_order] * 100.0
    bars = axes[0].barh(
        y,
        rf_mean_sorted,
        xerr=rf_std_sorted,
        capsize=3,
        color="#27AE60",
        alpha=0.88,
        edgecolor="#222222",
        linewidth=0.6,
        label="Mean ± Std (3 OvR trees)",
    )
    for c_idx, lbl in enumerate(LABEL_ORDER):
        axes[0].scatter(
            rf_matrix[c_idx, rf_order] * 100.0,
            y,
            color=LABEL_COLORS[lbl],
            edgecolor="white",
            s=42,
            zorder=5,
            label=f"{lbl} vs Rest",
        )
    for idx_pos, (bar, v, s, feat_idx) in enumerate(zip(bars, rf_mean_sorted, rf_std_sorted, rf_order)):
        max_dot = float(rf_matrix[:, feat_idx].max() * 100.0)
        x_text = max(v + s, max_dot) + 1.6
        axes[0].text(x_text, bar.get_y() + bar.get_height() / 2.0, f"{v:.1f}%", va="center", fontsize=8.3)
    axes[0].set_yticks(y)
    axes[0].set_yticklabels(rf_cols_sorted)
    axes[0].invert_yaxis()
    axes[0].set_xlabel("Relative Feature Importance (%)")
    axes[0].set_title("RandomForest (OvR) Feature Importance")
    axes[0].set_xlim(0, max((rf_matrix.max() * 100.0), (rf_mean_sorted + rf_std_sorted).max()) + 16.0)
    axes[0].legend(loc="lower right", fontsize=8.0)

    # Right: LR OvR |coefficient| per class (standardized features)
    lr_cols_sorted = [feature_cols[i] for i in lr_order]
    width = 0.26
    for c_idx, lbl in enumerate(LABEL_ORDER):
        vals = lr_matrix[c_idx, lr_order]
        axes[1].barh(
            y + (c_idx - 1) * width,
            vals,
            height=width,
            color=LABEL_COLORS[lbl],
            edgecolor="white",
            label=f"{lbl} vs Rest",
        )
    axes[1].set_yticks(y)
    axes[1].set_yticklabels(lr_cols_sorted)
    axes[1].invert_yaxis()
    axes[1].set_xlabel("|Standardized Coefficient|")
    axes[1].set_title("LogisticRegression (OvR) |Coefficients|")
    axes[1].legend(loc="lower right", fontsize=8.2)

    for ax in axes:
        sns.despine(ax=ax)
    fig.tight_layout()
    out_path = out_dir / "04_feature_importance.png"
    fig.savefig(out_path)
    plt.close(fig)

    summary = {
        "random_forest_mean_importance": {
            feature_cols[i]: round(float(rf_mean[i]), 6) for i in rf_order
        },
        "random_forest_per_class_importance": {
            lbl: {feature_cols[j]: round(float(rf_matrix[c_idx, j]), 6) for j in rf_order}
            for c_idx, lbl in enumerate(LABEL_ORDER)
        },
        "logistic_regression_abs_coef_per_class": {
            lbl: {feature_cols[j]: round(float(lr_matrix[c_idx, j]), 6) for j in lr_order}
            for c_idx, lbl in enumerate(LABEL_ORDER)
        },
        "logistic_regression_signed_coef_per_class": {
            lbl: {feature_cols[j]: round(float(lr_ovr.estimators_[c_idx].coef_[0, j]), 6) for j in lr_order}
            for c_idx, lbl in enumerate(LABEL_ORDER)
        },
    }
    return out_path, summary


def _plot_train_vs_val_log_loss(
    rf_curve: dict[str, Any],
    lr_curve: dict[str, Any],
    out_dir: Path,
) -> Path:
    fig, axes = plt.subplots(1, 2, figsize=(12.6, 5.1))

    # Left: RandomForest OvR vs n_estimators
    axes[0].plot(
        rf_curve["x"],
        rf_curve["train_log_loss"],
        marker="o",
        markersize=4,
        linewidth=2.0,
        color="#2980B9",
        label=f"Train (final = {rf_curve['train_log_loss'][-1]:.5f})",
    )
    axes[0].plot(
        rf_curve["x"],
        rf_curve["val_log_loss"],
        marker="s",
        markersize=4,
        linewidth=2.0,
        linestyle="--",
        color="#E74C3C",
        label=f"Validation (final = {rf_curve['val_log_loss'][-1]:.5f})",
    )
    axes[0].set_title("RandomForest (OvR) — Train vs Val Log Loss")
    axes[0].set_xlabel("Number of Trees (n_estimators)")
    axes[0].set_ylabel("Multi-class Log Loss")
    axes[0].set_xticks([1, 5, 10, 15, 20, 25, 30])
    axes[0].legend(loc="upper left", fontsize=8.8)

    # Right: LogisticRegression OvR vs training set size
    axes[1].plot(
        lr_curve["x"],
        lr_curve["train_log_loss"],
        marker="o",
        markersize=5,
        linewidth=2.0,
        color="#27AE60",
        label=f"Train (final = {lr_curve['train_log_loss'][-1]:.5f})",
    )
    axes[1].plot(
        lr_curve["x"],
        lr_curve["val_log_loss"],
        marker="s",
        markersize=5,
        linewidth=2.0,
        linestyle="--",
        color="#E67E22",
        label=f"Validation (final = {lr_curve['val_log_loss'][-1]:.5f})",
    )
    axes[1].set_title("LogisticRegression (OvR) — Train vs Val Log Loss")
    axes[1].set_xlabel("Training Sample Count")
    axes[1].set_ylabel("Multi-class Log Loss")
    axes[1].xaxis.set_major_formatter(plt.FuncFormatter(lambda x, _p: f"{int(x/1000)}k"))
    axes[1].legend(loc="upper right", fontsize=8.8)

    for ax in axes:
        sns.despine(ax=ax)
    fig.tight_layout()
    out_path = out_dir / "05_train_vs_val_log_loss.png"
    fig.savefig(out_path)
    plt.close(fig)
    return out_path


def _write_classification_report_text(
    metrics_payload: dict[str, Any],
    out_path: Path,
) -> None:
    lines = [
        "Password Strength Classification (AI-ML-085) — Evaluation Report",
        "=" * 70,
        f"Features ({len(CORE_FEATURES)}): {', '.join(CORE_FEATURES)}",
        f"Split: Stratified {int((1 - TEST_SIZE) * 100)}/{int(TEST_SIZE * 100)} "
        f"(train={metrics_payload['split']['train_rows']:,}, test={metrics_payload['split']['test_rows']:,}, "
        f"random_state={RANDOM_STATE})",
        f"CV: {CV_SPLITS}-fold StratifiedKFold on training set (shuffle=True, random_state={RANDOM_STATE})",
        "",
    ]
    for res in metrics_payload["all_models"]:
        cv = res["cv_3fold"]
        lines.extend(
            [
                f"Model: {res['model_name']}",
                "-" * 70,
                f"  Test Accuracy      : {res['accuracy']:.6f} ({res['accuracy']*100:.4f}%)",
                f"  Test Macro Prec    : {res['macro_precision']:.6f} ({res['macro_precision']*100:.4f}%)",
                f"  Test Macro Recall  : {res['macro_recall']:.6f} ({res['macro_recall']*100:.4f}%)",
                f"  Test Macro F1      : {res['macro_f1']:.6f} ({res['macro_f1']*100:.4f}%)",
                f"  Test ROC-AUC (OvR) : {res['roc_auc_ovr_macro']:.6f}",
                f"  Train Log Loss     : {res['train_log_loss']:.6f}",
                f"  Test Log Loss      : {res['test_log_loss']:.6f}",
                f"  Train Time         : {res['train_seconds']:.3f}s",
                f"  3-Fold CV Accuracy : {cv['cv_accuracy_mean']:.6f} ± {cv['cv_accuracy_std']:.6f}",
                f"  3-Fold CV Prec (M) : {cv['cv_macro_precision_mean']:.6f} ± {cv['cv_macro_precision_std']:.6f}",
                f"  3-Fold CV Rec (M)  : {cv['cv_macro_recall_mean']:.6f} ± {cv['cv_macro_recall_std']:.6f}",
                f"  3-Fold CV F1 (M)   : {cv['cv_macro_f1_mean']:.6f} ± {cv['cv_macro_f1_std']:.6f}",
                f"  3-Fold CV AUC OvR  : {cv['cv_roc_auc_ovr_mean']:.6f} ± {cv['cv_roc_auc_ovr_std']:.6f}",
                f"  3-Fold CV Log Loss : {cv['cv_log_loss_mean']:.6f} ± {cv['cv_log_loss_std']:.6f}",
                "",
                "  Per-Class Test Metrics:",
            ]
        )
        for lbl in LABEL_ORDER:
            cm_row = res["per_class_metrics"][lbl]
            lines.append(
                f"    {lbl:<7s} | P={cm_row['precision']:.6f} | R={cm_row['recall']:.6f} | "
                f"F1={cm_row['f1_score']:.6f} | AUC={cm_row['roc_auc_ovr']:.6f} | support={cm_row['support']:,}"
            )
        lines.extend(["", f"  Confusion Matrix (rows=actual, cols=predicted {LABEL_ORDER}):"])
        for lbl, row in zip(LABEL_ORDER, res["confusion_matrix"]):
            lines.append(f"    {lbl:<7s}: {row}")
        lines.append("")

    lines.extend(
        [
            "Why Scores Are Near 100% / 100%",
            "-" * 70,
            metrics_payload["score_explanation"]["explanation"],
            f"Length bounds per class: {metrics_payload['score_explanation']['length_bounds_per_class']}",
            f"Exact length-rule agreement: {metrics_payload['score_explanation']['length_rule_agreement']*100:.4f}%",
            f"Char counts sum == length rate: {metrics_payload['score_explanation']['char_counts_sum_equals_length_rate']*100:.4f}%",
            "",
        ]
    )
    out_path.write_text("\n".join(lines), encoding="utf-8")


def train_and_evaluate(
    feat_df: pd.DataFrame,
    out_dir: Path = MODEL_DIR,
) -> dict[str, Any]:
    """Train both OvR pipelines, run 3-fold CV, save compressed models and 5 charts."""
    out_dir.mkdir(parents=True, exist_ok=True)

    feature_cols = list(CORE_FEATURES)
    X = feat_df[feature_cols].to_numpy(dtype=np.float64)
    y = feat_df["strength"].to_numpy(dtype=np.int64)

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=y,
    )
    y_test_bin = label_binarize(y_test, classes=CLASSES)

    # Dedicated inner stratified split strictly inside X_train for train-vs-val log-loss curves
    X_inner_tr, X_inner_val, y_inner_tr, y_inner_val = train_test_split(
        X_train,
        y_train,
        test_size=0.2,
        random_state=RANDOM_STATE,
        stratify=y_train,
    )

    cv = StratifiedKFold(n_splits=CV_SPLITS, shuffle=True, random_state=RANDOM_STATE)
    scoring = {
        "accuracy": "accuracy",
        "macro_precision": "precision_macro",
        "macro_recall": "recall_macro",
        "macro_f1": "f1_macro",
        "roc_auc_ovr": "roc_auc_ovr",
        "neg_log_loss": "neg_log_loss",
    }

    pipelines = _build_pipelines()
    results: list[dict[str, Any]] = []
    roc_data: list[tuple[str, dict[str, Any]]] = []
    fitted_pipes: dict[str, Pipeline] = {}
    saved_model_paths: dict[str, str] = {}

    for name, slug, pipe in pipelines:
        print(f"Running {CV_SPLITS}-fold stratified CV for {name}...")
        cv_scores = cross_validate(
            clone(pipe),
            X_train,
            y_train,
            cv=cv,
            scoring=scoring,
            n_jobs=-1,
            return_train_score=False,
        )
        cv_summary = {
            "cv_accuracy_mean": round(float(cv_scores["test_accuracy"].mean()), 6),
            "cv_accuracy_std": round(float(cv_scores["test_accuracy"].std(ddof=1)), 6),
            "cv_macro_precision_mean": round(float(cv_scores["test_macro_precision"].mean()), 6),
            "cv_macro_precision_std": round(float(cv_scores["test_macro_precision"].std(ddof=1)), 6),
            "cv_macro_recall_mean": round(float(cv_scores["test_macro_recall"].mean()), 6),
            "cv_macro_recall_std": round(float(cv_scores["test_macro_recall"].std(ddof=1)), 6),
            "cv_macro_f1_mean": round(float(cv_scores["test_macro_f1"].mean()), 6),
            "cv_macro_f1_std": round(float(cv_scores["test_macro_f1"].std(ddof=1)), 6),
            "cv_roc_auc_ovr_mean": round(float(cv_scores["test_roc_auc_ovr"].mean()), 6),
            "cv_roc_auc_ovr_std": round(float(cv_scores["test_roc_auc_ovr"].std(ddof=1)), 6),
            "cv_log_loss_mean": round(float((-cv_scores["test_neg_log_loss"]).mean()), 6),
            "cv_log_loss_std": round(float((-cv_scores["test_neg_log_loss"]).std(ddof=1)), 6),
            "fold_scores": {
                "accuracy": [round(float(v), 6) for v in cv_scores["test_accuracy"]],
                "macro_precision": [round(float(v), 6) for v in cv_scores["test_macro_precision"]],
                "macro_recall": [round(float(v), 6) for v in cv_scores["test_macro_recall"]],
                "macro_f1": [round(float(v), 6) for v in cv_scores["test_macro_f1"]],
                "roc_auc_ovr": [round(float(v), 6) for v in cv_scores["test_roc_auc_ovr"]],
                "log_loss": [round(float(-v), 6) for v in cv_scores["test_neg_log_loss"]],
            },
        }

        print(f"Fitting final {name} on full training split ({len(X_train):,} rows)...")
        t0 = time.perf_counter()
        pipe.fit(X_train, y_train)
        train_sec = time.perf_counter() - t0

        t1 = time.perf_counter()
        y_pred = pipe.predict(X_test)
        y_proba_test = pipe.predict_proba(X_test)
        pred_sec = time.perf_counter() - t1
        y_proba_train = pipe.predict_proba(X_train)

        acc = float(accuracy_score(y_test, y_pred))
        prec_macro = float(precision_score(y_test, y_pred, average="macro", zero_division=0))
        rec_macro = float(recall_score(y_test, y_pred, average="macro", zero_division=0))
        f1_macro = float(f1_score(y_test, y_pred, average="macro", zero_division=0))
        f1_weighted = float(f1_score(y_test, y_pred, average="weighted", zero_division=0))
        roc_ovr_macro = float(roc_auc_score(y_test_bin, y_proba_test, multi_class="ovr", average="macro"))
        roc_ovr_weighted = float(roc_auc_score(y_test_bin, y_proba_test, multi_class="ovr", average="weighted"))
        tr_ll = float(log_loss(y_train, y_proba_train, labels=CLASSES))
        te_ll = float(log_loss(y_test, y_proba_test, labels=CLASSES))
        cm = confusion_matrix(y_test, y_pred, labels=CLASSES)
        cls_report_dict = classification_report(
            y_test,
            y_pred,
            labels=CLASSES,
            target_names=LABEL_ORDER,
            output_dict=True,
            zero_division=0,
        )

        # ROC curves per class + macro average
        fpr_map: dict[str, list[float]] = {}
        tpr_map: dict[str, list[float]] = {}
        auc_map: dict[str, float] = {}
        all_fpr_list = []
        for cid, lbl in enumerate(LABEL_ORDER):
            fpr_c, tpr_c, _ = roc_curve(y_test_bin[:, cid], y_proba_test[:, cid])
            auc_c = float(auc(fpr_c, tpr_c))
            # Downsample very long ROC arrays slightly only if huge (keeps exact curve shape)
            if len(fpr_c) > 500:
                idx = np.linspace(0, len(fpr_c) - 1, 500, dtype=int)
                fpr_plot, tpr_plot = fpr_c[idx], tpr_c[idx]
            else:
                fpr_plot, tpr_plot = fpr_c, tpr_c
            fpr_map[lbl] = fpr_plot.tolist()
            tpr_map[lbl] = tpr_plot.tolist()
            auc_map[lbl] = round(auc_c, 6)
            all_fpr_list.append((fpr_c, tpr_c))

        mean_fpr = np.unique(np.concatenate([f for f, _ in all_fpr_list]))
        mean_tpr = np.zeros_like(mean_fpr)
        for f, t in all_fpr_list:
            mean_tpr += np.interp(mean_fpr, f, t)
        mean_tpr /= len(CLASSES)
        macro_auc_interp = float(auc(mean_fpr, mean_tpr))
        if len(mean_fpr) > 500:
            idx = np.linspace(0, len(mean_fpr) - 1, 500, dtype=int)
            mf_plot, mt_plot = mean_fpr[idx], mean_tpr[idx]
        else:
            mf_plot, mt_plot = mean_fpr, mean_tpr

        roc_data.append(
            (
                name,
                {
                    "fpr": fpr_map,
                    "tpr": tpr_map,
                    "auc": auc_map,
                    "macro_fpr": mf_plot.tolist(),
                    "macro_tpr": mt_plot.tolist(),
                    "macro_auc": round(roc_ovr_macro, 6),
                    "macro_auc_interp": round(macro_auc_interp, 6),
                },
            )
        )

        per_class_metrics = {
            lbl: {
                "precision": round(float(cls_report_dict[lbl]["precision"]), 6),
                "recall": round(float(cls_report_dict[lbl]["recall"]), 6),
                "f1_score": round(float(cls_report_dict[lbl]["f1-score"]), 6),
                "roc_auc_ovr": auc_map[lbl],
                "support": int(cls_report_dict[lbl]["support"]),
            }
            for lbl in LABEL_ORDER
        }

        # Save each pipeline with joblib compress=3
        pipe_path = out_dir / f"{slug}.joblib"
        joblib.dump(
            {
                "model": pipe,
                "model_name": name,
                "feature_columns": feature_cols,
                "label_map": LABEL_MAP,
            },
            pipe_path,
            compress=3,
        )
        saved_model_paths[name] = str(pipe_path)
        fitted_pipes[name] = pipe

        results.append(
            {
                "model_name": name,
                "feature_set": f"Core {len(feature_cols)}",
                "num_features": len(feature_cols),
                "accuracy": round(acc, 6),
                "macro_precision": round(prec_macro, 6),
                "macro_recall": round(rec_macro, 6),
                "macro_f1": round(f1_macro, 6),
                "weighted_f1": round(f1_weighted, 6),
                "roc_auc_ovr_macro": round(roc_ovr_macro, 6),
                "roc_auc_ovr_weighted": round(roc_ovr_weighted, 6),
                "train_log_loss": round(tr_ll, 6),
                "test_log_loss": round(te_ll, 6),
                "train_seconds": round(train_sec, 3),
                "predict_seconds": round(pred_sec, 3),
                "confusion_matrix": cm.tolist(),
                "per_class_metrics": per_class_metrics,
                "classification_report": cls_report_dict,
                "cv_3fold": cv_summary,
                "saved_model_path": str(pipe_path),
                "saved_model_bytes": int(pipe_path.stat().st_size),
            }
        )

    # Compute genuine train vs validation log-loss curves (using inner split of X_train)
    print("Computing train vs validation log-loss curves...")
    rf_curve = _compute_rf_log_loss_curve(
        pipelines[0][2], X_inner_tr, y_inner_tr, X_inner_val, y_inner_val
    )
    lr_curve = _compute_lr_log_loss_curve(
        pipelines[1][2], X_inner_tr, y_inner_tr, X_inner_val, y_inner_val
    )

    # Select best model by Macro F1, then ROC-AUC OvR, then lowest Test Log Loss
    best_record = max(
        results,
        key=lambda r: (r["macro_f1"], r["roc_auc_ovr_macro"], -r["test_log_loss"]),
    )
    best_name = best_record["model_name"]
    best_pipe = fitted_pipes[best_name]
    best_model_path = out_dir / "best_model.joblib"
    joblib.dump(
        {
            "model": best_pipe,
            "model_name": best_name,
            "feature_columns": feature_cols,
            "label_map": LABEL_MAP,
        },
        best_model_path,
        compress=3,
    )

    # Generate all 5 required charts
    cmp_chart = _plot_model_comparison(results, out_dir)
    cm_chart = _plot_confusion_matrices(results, out_dir)
    roc_chart = _plot_roc_curves(roc_data, out_dir)
    fi_chart, fi_summary = _plot_feature_importance(
        fitted_pipes["RandomForest (OvR)"],
        fitted_pipes["LogisticRegression (OvR)"],
        feature_cols,
        out_dir,
    )
    ll_chart = _plot_train_vs_val_log_loss(rf_curve, lr_curve, out_dir)

    score_explanation = _analyze_near_perfect_score(feat_df)

    metrics_payload: dict[str, Any] = {
        "split": {
            "train_rows": int(len(X_train)),
            "test_rows": int(len(X_test)),
            "inner_train_rows": int(len(X_inner_tr)),
            "inner_val_rows": int(len(X_inner_val)),
            "test_size": TEST_SIZE,
            "random_state": RANDOM_STATE,
            "stratified": True,
            "cv_folds": CV_SPLITS,
        },
        "best_model_name": best_name,
        "best_model_features": feature_cols,
        "best_model_metrics": best_record,
        "all_models": results,
        "feature_importances": fi_summary,
        "log_loss_curves": {
            "random_forest_ovr_by_trees": rf_curve,
            "logistic_regression_ovr_by_samples": lr_curve,
        },
        "score_explanation": score_explanation,
        "artifacts": {
            "best_model_joblib": str(best_model_path),
            "best_model_bytes": int(best_model_path.stat().st_size),
            "model_joblibs": saved_model_paths,
            "classification_report_txt": str(out_dir / "classification_report.txt"),
            "model_comparison_chart": str(cmp_chart),
            "confusion_matrices_chart": str(cm_chart),
            "roc_curves_chart": str(roc_chart),
            "feature_importance_chart": str(fi_chart),
            "log_loss_chart": str(ll_chart),
        },
    }

    report_txt_path = out_dir / "classification_report.txt"
    _write_classification_report_text(metrics_payload, report_txt_path)

    metrics_path = out_dir / "metrics.json"
    metrics_path.write_text(json.dumps(metrics_payload, indent=2), encoding="utf-8")
    return metrics_payload


def main() -> None:
    feat_path = OUTPUT_DIR / "feature_dataset_anonymized.csv"
    if not feat_path.exists():
        raise FileNotFoundError(f"Anonymized feature dataset not found at {feat_path}. Run main.py first.")
    print(f"Loading anonymized features from {feat_path}...")
    feat_df = pd.read_csv(feat_path)
    assert "password" not in feat_df.columns
    payload = train_and_evaluate(feat_df, MODEL_DIR)

    print("\n=== Final Evaluation Summary ===")
    for res in payload["all_models"]:
        cv = res["cv_3fold"]
        print(
            f"{res['model_name']}: "
            f"Acc={res['accuracy']*100:.4f}% | "
            f"MacroP={res['macro_precision']*100:.4f}% | "
            f"MacroR={res['macro_recall']*100:.4f}% | "
            f"MacroF1={res['macro_f1']*100:.4f}% | "
            f"ROC-AUC OvR={res['roc_auc_ovr_macro']:.6f} | "
            f"CV F1={cv['cv_macro_f1_mean']*100:.4f}%±{cv['cv_macro_f1_std']*100:.4f}% | "
            f"TrainLL={res['train_log_loss']:.5f} | TestLL={res['test_log_loss']:.5f}"
        )
    print(f"Best model (saved compress=3): {payload['best_model_name']}")


if __name__ == "__main__":
    main()
