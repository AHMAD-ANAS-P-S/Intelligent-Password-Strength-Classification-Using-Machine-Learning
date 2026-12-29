"""Exploratory Data Analysis & chart generation (9 charts, zero raw passwords).

All charts are rendered strictly from aggregated/numeric structural features.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from config import CORE_FEATURES, EDA_DIR, LABEL_COLORS, LABEL_ORDER

sns.set_theme(style="whitegrid", context="notebook")
plt.rcParams.update(
    {
        "figure.dpi": 150,
        "savefig.dpi": 150,
        "axes.titlesize": 13,
        "axes.titleweight": "bold",
        "axes.labelsize": 11,
        "legend.frameon": True,
        "figure.facecolor": "white",
    }
)


def _palette() -> list[str]:
    return [LABEL_COLORS[lbl] for lbl in LABEL_ORDER]


def plot_class_distribution(df: pd.DataFrame, out_dir: Path) -> Path:
    counts = df["strength_label"].value_counts().reindex(LABEL_ORDER, fill_value=0)
    total = int(counts.sum())
    pcts = counts / total * 100.0

    fig, ax = plt.subplots(figsize=(8.2, 5.2))
    bars = ax.bar(LABEL_ORDER, counts.values, color=_palette(), width=0.58, edgecolor="#222222", linewidth=0.8)

    for bar, cnt, pct in zip(bars, counts.values, pcts.values):
        ax.text(
            bar.get_x() + bar.get_width() / 2.0,
            bar.get_height() + total * 0.015,
            f"{int(cnt):,}\n({pct:.2f}%)",
            ha="center",
            va="bottom",
            fontsize=10.5,
            fontweight="bold",
        )

    ax.set_title(f"Password Strength Class Distribution (n = {total:,})")
    ax.set_xlabel("Strength Class")
    ax.set_ylabel("Number of Passwords")
    ax.set_ylim(0, counts.max() * 1.19)
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, _p: f"{int(x):,}"))
    sns.despine(ax=ax)
    fig.tight_layout()

    out_path = out_dir / "01_class_distribution.png"
    fig.savefig(out_path)
    plt.close(fig)
    return out_path


def plot_length_distribution_by_class(df: pd.DataFrame, out_dir: Path) -> Path:
    cap = 30
    above_cap = int((df["length"] > cap).sum())
    max_len = int(df["length"].max())
    sub = df.loc[df["length"] <= cap]

    fig, ax = plt.subplots(figsize=(10.2, 5.5))
    bins = np.arange(0.5, cap + 1.5, 1.0)
    for lbl in LABEL_ORDER:
        vals = sub.loc[sub["strength_label"] == lbl, "length"]
        n_cls = int((df["strength_label"] == lbl).sum())
        ax.hist(
            vals,
            bins=bins,
            density=True,
            alpha=0.52,
            color=LABEL_COLORS[lbl],
            edgecolor="white",
            linewidth=0.5,
            label=f"{lbl} (n = {n_cls:,})",
        )

    ax.set_title(f"Password Length Density by Strength Class (Lengths 1–{cap})")
    ax.set_xlabel("Password Length (characters)")
    ax.set_ylabel("Density")
    ax.set_xticks(range(1, cap + 1, 2))
    ax.legend(title="Strength Class")
    ax.text(
        0.99,
        0.72,
        f"Note: {above_cap:,} passwords > {cap} chars\n(max length = {max_len})",
        transform=ax.transAxes,
        ha="right",
        va="top",
        fontsize=9,
        bbox={"boxstyle": "round,pad=0.35", "facecolor": "#F8F9FA", "edgecolor": "#CCCCCC"},
    )
    sns.despine(ax=ax)
    fig.tight_layout()

    out_path = out_dir / "02_length_distribution_by_class.png"
    fig.savefig(out_path)
    plt.close(fig)
    return out_path


def plot_length_boxplot_by_class(df: pd.DataFrame, out_dir: Path) -> Path:
    fig, axes = plt.subplots(1, 2, figsize=(11.6, 5.2), gridspec_kw={"width_ratios": [1.4, 1.0]})

    # Left: zoomed 0-28 boxplot for clear quartile comparison
    sns.boxplot(
        data=df,
        x="strength_label",
        y="length",
        hue="strength_label",
        order=LABEL_ORDER,
        hue_order=LABEL_ORDER,
        palette=LABEL_COLORS,
        legend=False,
        showfliers=False,
        width=0.52,
        ax=axes[0],
    )
    axes[0].set_title("Password Length Boxplot (Outliers Hidden)")
    axes[0].set_xlabel("Strength Class")
    axes[0].set_ylabel("Password Length (characters)")
    axes[0].set_ylim(0, 26)

    # Annotate medians and means cleanly above each box/upper whisker
    for i, lbl in enumerate(LABEL_ORDER):
        s = df.loc[df["strength_label"] == lbl, "length"]
        q1 = float(np.percentile(s, 25))
        q3 = float(np.percentile(s, 75))
        upper_whisker = float(min(s.max(), q3 + 1.5 * (q3 - q1)))
        med = float(s.median())
        mean = float(s.mean())
        axes[0].text(
            i,
            upper_whisker + 0.65,
            f"med={med:.0f}\nmean={mean:.1f}",
            ha="center",
            va="bottom",
            fontsize=8.5,
            fontweight="bold",
            color="#111111",
        )

    # Right: full-range strip/percentile summary (p10-p90 + min/max note)
    rows = []
    for lbl in LABEL_ORDER:
        s = df.loc[df["strength_label"] == lbl, "length"]
        rows.append(
            {
                "label": lbl,
                "p5": float(np.percentile(s, 5)),
                "p25": float(np.percentile(s, 25)),
                "p50": float(np.percentile(s, 50)),
                "p75": float(np.percentile(s, 75)),
                "p95": float(np.percentile(s, 95)),
                "max": int(s.max()),
            }
        )
    y_pos = np.arange(len(LABEL_ORDER))
    for i, r in enumerate(rows):
        color = LABEL_COLORS[r["label"]]
        axes[1].plot([r["p5"], r["p95"]], [i, i], color=color, linewidth=3, alpha=0.65)
        axes[1].plot([r["p25"], r["p75"]], [i, i], color=color, linewidth=10, alpha=0.9)
        axes[1].scatter([r["p50"]], [i], color="white", edgecolor="#111111", s=70, zorder=5)
        axes[1].text(r["p95"] + 0.5, i, f"max={r['max']}", va="center", fontsize=8.8)
    axes[1].set_yticks(y_pos)
    axes[1].set_yticklabels(LABEL_ORDER)
    axes[1].set_xlabel("Password Length (p5–p95 range, IQR thick bar)")
    axes[1].set_title("Length Percentiles by Class")
    axes[1].set_xlim(0, max(r["p95"] for r in rows) + 7)
    axes[1].invert_yaxis()

    for ax in axes:
        sns.despine(ax=ax)
    fig.tight_layout()

    out_path = out_dir / "03_length_boxplot_by_class.png"
    fig.savefig(out_path)
    plt.close(fig)
    return out_path


def plot_character_counts_by_class(df: pd.DataFrame, out_dir: Path) -> Path:
    means = df.groupby("strength_label")[CORE_FEATURES].mean().reindex(LABEL_ORDER)
    x = np.arange(len(CORE_FEATURES))
    width = 0.25

    fig, ax = plt.subplots(figsize=(10.5, 5.6))
    for idx, lbl in enumerate(LABEL_ORDER):
        vals = means.loc[lbl].to_numpy()
        bars = ax.bar(
            x + (idx - 1) * width,
            vals,
            width=width,
            label=lbl,
            color=LABEL_COLORS[lbl],
            edgecolor="#222222",
            linewidth=0.6,
        )
        for bar, v in zip(bars, vals):
            ax.text(
                bar.get_x() + bar.get_width() / 2.0,
                bar.get_height() + 0.22,
                f"{v:.2f}",
                ha="center",
                va="bottom",
                fontsize=8.2,
                rotation=0,
            )

    pretty_names = ["Length", "Special", "Digit", "Uppercase", "Lowercase"]
    ax.set_xticks(x)
    ax.set_xticklabels(pretty_names, fontsize=11)
    ax.set_ylabel("Mean Character Count")
    ax.set_title("Mean Core Character Counts by Strength Class")
    ax.set_ylim(0, means.to_numpy().max() * 1.18)
    ax.legend(title="Strength Class")
    sns.despine(ax=ax)
    fig.tight_layout()

    out_path = out_dir / "04_character_counts_by_class.png"
    fig.savefig(out_path)
    plt.close(fig)
    return out_path


def plot_feature_distributions_grid(df: pd.DataFrame, out_dir: Path) -> Path:
    features = [
        ("special", "Special Character Count", 6),
        ("digit", "Digit Count", 10),
        ("uppercase", "Uppercase Letter Count", 10),
        ("lowercase", "Lowercase Letter Count", 18),
    ]

    fig, axes = plt.subplots(2, 2, figsize=(12.2, 8.6))
    axes = axes.ravel()

    for ax, (col, title, cap) in zip(axes, features):
        overflow = int((df[col] > cap).sum())
        max_val = int(df[col].max())
        bins = np.arange(0, cap + 2)
        grouped_props = {}
        for lbl in LABEL_ORDER:
            s = df.loc[df["strength_label"] == lbl, col].clip(upper=cap)
            counts = s.value_counts().reindex(range(0, cap + 1), fill_value=0)
            grouped_props[lbl] = (counts / len(s) * 100.0).to_numpy()

        x = np.arange(0, cap + 1)
        width = 0.27
        for i, lbl in enumerate(LABEL_ORDER):
            ax.bar(
                x + (i - 1) * width,
                grouped_props[lbl],
                width=width,
                color=LABEL_COLORS[lbl],
                alpha=0.9,
                label=lbl,
            )

        tick_labels = [str(v) for v in range(0, cap)] + [f"{cap}+"]
        ax.set_xticks(x)
        ax.set_xticklabels(tick_labels)
        ax.set_title(title)
        ax.set_xlabel(f"Count (capped at {cap}+; max={max_val}, >{cap}: {overflow:,})")
        ax.set_ylabel("Share Within Class (%)")
        ax.legend(fontsize=8.5)
        sns.despine(ax=ax)

    fig.suptitle("Distribution of Character Type Counts by Strength Class", fontsize=14, fontweight="bold", y=1.01)
    fig.tight_layout()

    out_path = out_dir / "05_feature_distributions_grid.png"
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_character_composition_stacked(df: pd.DataFrame, out_dir: Path) -> Path:
    ratio_cols = ["lower_ratio", "upper_ratio", "digit_ratio", "special_ratio"]
    display_names = ["Lowercase", "Uppercase", "Digit", "Special"]
    comp_colors = ["#3498DB", "#9B59B6", "#F1C40F", "#E67E22"]

    means = df.groupby("strength_label")[ratio_cols].mean().reindex(LABEL_ORDER) * 100.0

    fig, ax = plt.subplots(figsize=(9.0, 5.4))
    bottom = np.zeros(len(LABEL_ORDER))
    for col, name, color in zip(ratio_cols, display_names, comp_colors):
        vals = means[col].to_numpy()
        bars = ax.bar(LABEL_ORDER, vals, bottom=bottom, width=0.55, color=color, edgecolor="white", label=name)
        for i, v in enumerate(vals):
            if v >= 4.0:
                ax.text(
                    i,
                    bottom[i] + v / 2.0,
                    f"{v:.1f}%",
                    ha="center",
                    va="center",
                    fontsize=9.5,
                    fontweight="bold",
                    color="#111111" if color == "#F1C40F" else "white",
                )
        bottom += vals

    ax.set_title("Average Character Composition by Strength Class")
    ax.set_xlabel("Strength Class")
    ax.set_ylabel("Average Share of Password Length (%)")
    ax.set_ylim(0, 105)
    ax.legend(title="Character Type", bbox_to_anchor=(1.02, 1), loc="upper left")
    sns.despine(ax=ax)
    fig.tight_layout()

    out_path = out_dir / "06_character_composition_stacked.png"
    fig.savefig(out_path)
    plt.close(fig)
    return out_path


def plot_correlation_heatmap(df: pd.DataFrame, out_dir: Path) -> Path:
    cols = CORE_FEATURES + ["char_class_count", "shannon_entropy", "unique_chars", "strength"]
    corr = df[cols].corr(method="pearson")
    labels = [
        "Length",
        "Special",
        "Digit",
        "Uppercase",
        "Lowercase",
        "Char Classes",
        "Entropy",
        "Unique Chars",
        "Strength (0–2)",
    ]

    fig, ax = plt.subplots(figsize=(9.2, 7.6))
    sns.heatmap(
        corr,
        annot=True,
        fmt=".2f",
        cmap="RdBu_r",
        vmin=-1.0,
        vmax=1.0,
        center=0.0,
        square=True,
        linewidths=0.6,
        xticklabels=labels,
        yticklabels=labels,
        cbar_kws={"shrink": 0.82, "label": "Pearson r"},
        ax=ax,
    )
    ax.set_title("Correlation Heatmap of Structural Features & Strength")
    plt.setp(ax.get_xticklabels(), rotation=30, ha="right")
    plt.setp(ax.get_yticklabels(), rotation=0)
    fig.tight_layout()

    out_path = out_dir / "07_correlation_heatmap.png"
    fig.savefig(out_path)
    plt.close(fig)
    return out_path


def plot_length_vs_strength_rate(df: pd.DataFrame, out_dir: Path) -> Path:
    max_display = 24
    sub = df.loc[df["length"].between(1, max_display)]
    ct = pd.crosstab(sub["length"], sub["strength_label"]).reindex(columns=LABEL_ORDER, fill_value=0)
    totals = ct.sum(axis=1)
    pct = ct.div(totals, axis=0) * 100.0

    fig, (ax_top, ax_bot) = plt.subplots(
        2, 1, figsize=(11.2, 7.0), sharex=True, gridspec_kw={"height_ratios": [2.2, 1.0]}
    )

    x = pct.index.to_numpy()
    bottom = np.zeros(len(x), dtype=float)
    for lbl in LABEL_ORDER:
        vals = pct[lbl].to_numpy()
        ax_top.bar(
            x,
            vals,
            bottom=bottom,
            width=0.92,
            label=lbl,
            color=LABEL_COLORS[lbl],
            edgecolor="white",
            linewidth=0.5,
            alpha=0.92,
        )
        bottom += vals
    ax_top.axvline(7.5, color="#111111", linestyle="--", linewidth=1.2, alpha=0.8)
    ax_top.axvline(13.5, color="#111111", linestyle="--", linewidth=1.2, alpha=0.8)
    label_box = {"boxstyle": "round,pad=0.2", "facecolor": "white", "edgecolor": "#CCCCCC", "alpha": 0.95}
    ax_top.text(7.5, 103.5, "cutoff 7|8", ha="center", va="bottom", fontsize=8.5, fontweight="bold", bbox=label_box)
    ax_top.text(13.5, 103.5, "cutoff 13|14", ha="center", va="bottom", fontsize=8.5, fontweight="bold", bbox=label_box)
    ax_top.set_ylabel("Class Share (%)")
    ax_top.set_ylim(0, 115)
    ax_top.set_title(f"Password Strength Mix & Sample Count by Length (1–{max_display})")
    ax_top.legend(title="Strength Class", loc="upper left", bbox_to_anchor=(1.01, 1.0))

    ax_bot.bar(x, totals.to_numpy(), color="#34495E", alpha=0.88, width=0.75)
    ax_bot.set_xlabel("Password Length (characters)")
    ax_bot.set_ylabel("Count (n)")
    ax_bot.yaxis.set_major_formatter(plt.FuncFormatter(lambda y, _p: f"{int(y):,}"))
    ax_bot.set_xticks(x)

    sns.despine(ax=ax_top)
    sns.despine(ax=ax_bot)
    fig.tight_layout()

    out_path = out_dir / "08_length_vs_strength_rate.png"
    fig.savefig(out_path)
    plt.close(fig)
    return out_path


def plot_entropy_and_diversity_by_class(df: pd.DataFrame, out_dir: Path) -> Path:
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 5.3))

    # Left: Shannon entropy distribution (bits per char)
    bins = np.linspace(0.0, 5.2, 36)
    for lbl in LABEL_ORDER:
        vals = df.loc[df["strength_label"] == lbl, "shannon_entropy"]
        axes[0].hist(
            vals,
            bins=bins,
            density=True,
            alpha=0.5,
            color=LABEL_COLORS[lbl],
            edgecolor="white",
            linewidth=0.4,
            label=lbl,
        )
    axes[0].set_title("Shannon Entropy Density by Strength Class")
    axes[0].set_xlabel("Shannon Entropy (bits / character)")
    axes[0].set_ylabel("Density")
    axes[0].legend(title="Strength Class")

    # Right: Character class diversity (0..4 classes) per strength class
    ct = pd.crosstab(df["strength_label"], df["char_class_count"]).reindex(LABEL_ORDER, fill_value=0)
    pct = ct.div(ct.sum(axis=1), axis=0) * 100.0
    x = np.arange(len(LABEL_ORDER))
    class_cols = sorted(pct.columns.tolist())
    div_colors = sns.color_palette("viridis", len(class_cols))
    bottom = np.zeros(len(LABEL_ORDER))
    for col, color in zip(class_cols, div_colors):
        vals = pct[col].to_numpy()
        axes[1].bar(
            x,
            vals,
            bottom=bottom,
            width=0.56,
            color=color,
            edgecolor="white",
            label=f"{col} class{'es' if col != 1 else ''}",
        )
        for i, v in enumerate(vals):
            if v >= 4.0:
                axes[1].text(
                    i,
                    bottom[i] + v / 2.0,
                    f"{v:.1f}%",
                    ha="center",
                    va="center",
                    fontsize=8.5,
                    fontweight="bold",
                    color="white",
                )
        bottom += vals

    axes[1].set_xticks(x)
    axes[1].set_xticklabels(LABEL_ORDER)
    axes[1].set_ylim(0, 105)
    axes[1].set_title("Character-Class Diversity by Strength Class")
    axes[1].set_xlabel("Strength Class")
    axes[1].set_ylabel("Share Within Class (%)")
    axes[1].legend(title="Active Char Classes", bbox_to_anchor=(1.02, 1), loc="upper left")

    for ax in axes:
        sns.despine(ax=ax)
    fig.tight_layout()

    out_path = out_dir / "09_entropy_and_diversity_by_class.png"
    fig.savefig(out_path)
    plt.close(fig)
    return out_path


def compute_eda_summary(df: pd.DataFrame) -> dict[str, Any]:
    """Compute numeric EDA tables (zero raw passwords)."""
    core_by_class: dict[str, dict[str, dict[str, float]]] = {}
    for lbl in LABEL_ORDER:
        sub = df.loc[df["strength_label"] == lbl]
        core_by_class[lbl] = {}
        for col in CORE_FEATURES + ["shannon_entropy", "char_class_count"]:
            s = sub[col]
            core_by_class[lbl][col] = {
                "mean": round(float(s.mean()), 4),
                "std": round(float(s.std()), 4),
                "min": round(float(s.min()), 4),
                "median": round(float(s.median()), 4),
                "p95": round(float(np.percentile(s, 95)), 4),
                "max": round(float(s.max()), 4),
            }

    overall_core = {}
    for col in CORE_FEATURES + ["shannon_entropy", "char_class_count"]:
        s = df[col]
        overall_core[col] = {
            "mean": round(float(s.mean()), 4),
            "std": round(float(s.std()), 4),
            "min": round(float(s.min()), 4),
            "median": round(float(s.median()), 4),
            "p95": round(float(np.percentile(s, 95)), 4),
            "max": round(float(s.max()), 4),
        }

    corr_with_strength = {
        col: round(float(df[col].corr(df["strength"])), 4)
        for col in CORE_FEATURES + ["char_class_count", "shannon_entropy", "unique_chars"]
    }

    char_class_dist_by_strength = {}
    ct = pd.crosstab(df["strength_label"], df["char_class_count"]).reindex(LABEL_ORDER, fill_value=0)
    for lbl in LABEL_ORDER:
        char_class_dist_by_strength[lbl] = {str(int(k)): int(v) for k, v in ct.loc[lbl].items()}

    return {
        "overall_stats": overall_core,
        "stats_by_class": core_by_class,
        "correlation_with_strength": corr_with_strength,
        "char_class_count_by_strength": char_class_dist_by_strength,
        "passwords_length_gt_30": int((df["length"] > 30).sum()),
        "passwords_with_special": int((df["special"] > 0).sum()),
        "passwords_with_digit": int((df["digit"] > 0).sum()),
        "passwords_with_upper": int((df["uppercase"] > 0).sum()),
        "passwords_with_lower": int((df["lowercase"] > 0).sum()),
    }


def run_eda(df: pd.DataFrame, out_dir: Path = EDA_DIR) -> tuple[list[str], dict[str, Any]]:
    """Generate all 9 EDA charts and return their paths plus numeric summary."""
    out_dir.mkdir(parents=True, exist_ok=True)
    chart_paths = [
        plot_class_distribution(df, out_dir),
        plot_length_distribution_by_class(df, out_dir),
        plot_length_boxplot_by_class(df, out_dir),
        plot_character_counts_by_class(df, out_dir),
        plot_feature_distributions_grid(df, out_dir),
        plot_character_composition_stacked(df, out_dir),
        plot_correlation_heatmap(df, out_dir),
        plot_length_vs_strength_rate(df, out_dir),
        plot_entropy_and_diversity_by_class(df, out_dir),
    ]
    summary = compute_eda_summary(df)
    return [str(p) for p in chart_paths], summary
