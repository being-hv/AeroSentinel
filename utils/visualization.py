"""Visualization helpers for AeroSentinel CX (British Airways review analysis)."""

from __future__ import annotations

from collections import Counter
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib import rcParams

# ---------------------------------------------------------------------------
# Formal Cyberpunk Telemetry Palette
# ---------------------------------------------------------------------------
BG_CANVAS = "#09101d"
BG_PANEL = "#0c1526"
GRID_COLOR = "#1a2842"
TEXT_PRIMARY = "#e2eaf4"
TEXT_MUTED = "#8196b3"
BORDER_COLOR = "#1f3454"

CYAN = "#00f0ff"
EMERALD = "#10e8a6"
AMBER = "#f5a623"
CRIMSON = "#ff2a6d"
VIOLET = "#8b5cf6"
SLATE_BLUE = "#38bdf8"

SENTIMENT_COLORS = {
    "Positive": EMERALD,
    "Neutral": AMBER,
    "Negative": CRIMSON,
}

TOPIC_PALETTE = [CYAN, SLATE_BLUE, VIOLET, AMBER, EMERALD]

rcParams["figure.figsize"] = (8.5, 5.2)
rcParams["figure.dpi"] = 140
rcParams["savefig.dpi"] = 160
rcParams["font.family"] = "sans-serif"
rcParams["font.sans-serif"] = ["DejaVu Sans", "Arial", "Helvetica"]

REPO_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = REPO_ROOT / "data"
PLOTS_DIR = DATA_DIR / "plots"


def ensure_plot_directory() -> None:
    """Create the output directory for generated charts."""
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)


def _apply_cyberpunk_axes(fig: plt.Figure, ax: plt.Axes, title: str, xlabel: str = "", ylabel: str = "") -> None:
    """Apply consistent formal-cyberpunk styling to a matplotlib figure and axes."""
    fig.patch.set_facecolor(BG_CANVAS)
    ax.set_facecolor(BG_PANEL)

    ax.set_title(
        title.upper(),
        color=TEXT_PRIMARY,
        fontsize=12.5,
        fontweight="bold",
        pad=14,
        loc="left",
    )
    if xlabel:
        ax.set_xlabel(xlabel, color=TEXT_MUTED, fontsize=9.5, labelpad=8)
    if ylabel:
        ax.set_ylabel(ylabel, color=TEXT_MUTED, fontsize=9.5, labelpad=8)

    ax.tick_params(colors=TEXT_MUTED, labelsize=8.8, length=0)
    ax.grid(axis="y", color=GRID_COLOR, linestyle="--", linewidth=0.7, alpha=0.85)
    ax.set_axisbelow(True)

    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    for spine in ("left", "bottom"):
        ax.spines[spine].set_color(BORDER_COLOR)
        ax.spines[spine].set_linewidth(0.9)


def save_visualizations(df: pd.DataFrame) -> None:
    """Generate and save sentiment, rating, topic, and word frequency charts."""
    ensure_plot_directory()
    plt.style.use("dark_background")

    # 1. Sentiment Donut Chart (saved as sentiment_pie.png)
    sentiment_counts = df["Sentiment"].value_counts()
    colors = [SENTIMENT_COLORS.get(label, CYAN) for label in sentiment_counts.index]

    fig, ax = plt.subplots(figsize=(8.2, 5.0))
    fig.patch.set_facecolor(BG_CANVAS)
    ax.set_facecolor(BG_CANVAS)

    wedges, texts, autotexts = ax.pie(
        sentiment_counts.values,
        labels=None,
        colors=colors,
        autopct="%1.1f%%",
        startangle=140,
        pctdistance=0.77,
        wedgeprops={"width": 0.42, "edgecolor": BG_CANVAS, "linewidth": 3},
        textprops={"color": TEXT_PRIMARY, "fontsize": 9.5, "fontweight": "bold"},
    )
    for autotext in autotexts:
        autotext.set_color("#060a12")

    total_reviews = int(sentiment_counts.sum())
    ax.text(0, 0.06, f"{total_reviews}", ha="center", va="center", color=CYAN, fontsize=24, fontweight="bold")
    ax.text(0, -0.14, "TOTAL REVIEWS", ha="center", va="center", color=TEXT_MUTED, fontsize=8.0, fontweight="bold")

    ax.legend(
        wedges,
        [f"{label}  ({count})" for label, count in zip(sentiment_counts.index, sentiment_counts.values)],
        loc="center left",
        bbox_to_anchor=(0.92, 0.5),
        frameon=False,
        labelcolor=TEXT_PRIMARY,
        fontsize=9.5,
    )
    ax.set_title("SENTIMENT DISTRIBUTION", color=TEXT_PRIMARY, fontsize=12.5, fontweight="bold", pad=12, loc="left")
    fig.savefig(PLOTS_DIR / "sentiment_pie.png", bbox_inches="tight", facecolor=BG_CANVAS)
    plt.close(fig)

    # 2. Rating Distribution (saved as rating_histogram.png)
    fig, ax = plt.subplots(figsize=(8.2, 5.0))
    if "rating" in df.columns:
        rating_counts = df["rating"].value_counts().sort_index()
        bar_colors = [CRIMSON if r <= 2 else (AMBER if r == 3 else EMERALD) for r in rating_counts.index]
        bars = ax.bar(
            rating_counts.index.astype(str),
            rating_counts.values,
            color=bar_colors,
            edgecolor=BG_CANVAS,
            linewidth=1.5,
            width=0.62,
        )
        for bar in bars:
            height = bar.get_height()
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                height + max(rating_counts.values) * 0.03,
                f"{int(height)}",
                ha="center",
                va="bottom",
                color=TEXT_PRIMARY,
                fontsize=9,
                fontweight="bold",
            )
        ax.set_ylim(0, max(rating_counts.values) * 1.18)
        _apply_cyberpunk_axes(fig, ax, "Rating Distribution", "Star Rating (1–5)", "Review Count")
    else:
        ax.hist(df["Polarity"], bins=10, color=CYAN, edgecolor=BG_CANVAS, alpha=0.88)
        _apply_cyberpunk_axes(fig, ax, "Polarity Distribution", "Polarity Score", "Review Count")

    fig.savefig(PLOTS_DIR / "rating_histogram.png", bbox_inches="tight", facecolor=BG_CANVAS)
    plt.close(fig)

    # 3. Topic Distribution (saved as topic_distribution.png)
    fig, ax = plt.subplots(figsize=(8.2, 5.0))
    topic_counts = df["Topic"].value_counts().sort_index()
    topic_labels = [f"Topic {t}" for t in topic_counts.index]
    bar_colors = [TOPIC_PALETTE[i % len(TOPIC_PALETTE)] for i in range(len(topic_counts))]

    bars = ax.bar(topic_labels, topic_counts.values, color=bar_colors, edgecolor=BG_CANVAS, linewidth=1.4, width=0.62)
    for bar in bars:
        height = bar.get_height()
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            height + max(topic_counts.values) * 0.03,
            f"{int(height)}",
            ha="center",
            va="bottom",
            color=TEXT_PRIMARY,
            fontsize=9,
            fontweight="bold",
        )
    ax.set_ylim(0, max(topic_counts.values) * 1.18)
    _apply_cyberpunk_axes(fig, ax, "LDA Topic Distribution", "Topic Cluster", "Review Count")
    fig.savefig(PLOTS_DIR / "topic_distribution.png", bbox_inches="tight", facecolor=BG_CANVAS)
    plt.close(fig)

    # 4. Word Frequency Horizontal Bar Chart (saved as word_frequency.png)
    tokens: list[str] = []
    for review in df["clean_review"].fillna(""):
        tokens.extend(review.split())
    word_counter = Counter(tokens)
    top_words = word_counter.most_common(15)

    fig, ax = plt.subplots(figsize=(8.2, 5.2))
    if top_words:
        words, counts = zip(*reversed(top_words))
        gradient = np.linspace(0.35, 1.0, len(words))
        colors_grad = [plt.cm.cool(v) for v in gradient]
        bars = ax.barh(list(words), list(counts), color=colors_grad, edgecolor=BG_CANVAS, linewidth=0.9, height=0.68)
        for bar in bars:
            width = bar.get_width()
            ax.text(
                width + max(counts) * 0.02,
                bar.get_y() + bar.get_height() / 2,
                f"{int(width)}",
                va="center",
                ha="left",
                color=TEXT_PRIMARY,
                fontsize=8.2,
                fontweight="bold",
            )
        ax.set_xlim(0, max(counts) * 1.15)
        _apply_cyberpunk_axes(fig, ax, "Most Frequent Terms (Top 15)", "Frequency", "")
        ax.grid(axis="x", color=GRID_COLOR, linestyle="--", linewidth=0.7, alpha=0.85)
        ax.grid(axis="y", visible=False)
    fig.savefig(PLOTS_DIR / "word_frequency.png", bbox_inches="tight", facecolor=BG_CANVAS)
    plt.close(fig)


def plot_confusion_matrix(cm: list[list[int]]) -> plt.Figure:
    """Render a dark formal-cyberpunk confusion matrix heatmap for the dashboard."""
    plt.style.use("dark_background")
    matrix = np.array(cm)
    fig, ax = plt.subplots(figsize=(6.4, 4.4))
    fig.patch.set_facecolor(BG_CANVAS)
    ax.set_facecolor(BG_PANEL)

    cmap = sns.dark_palette(CYAN, as_cmap=True)
    sns.heatmap(
        matrix,
        annot=True,
        fmt="d",
        cmap=cmap,
        linewidths=1.2,
        linecolor=BG_CANVAS,
        cbar=False,
        annot_kws={"color": TEXT_PRIMARY, "fontsize": 11, "fontweight": "bold"},
        ax=ax,
    )
    ax.set_title("CONFUSION MATRIX", color=TEXT_PRIMARY, fontsize=11.5, fontweight="bold", pad=12, loc="left")
    ax.set_xlabel("Predicted Class Index", color=TEXT_MUTED, fontsize=9, labelpad=8)
    ax.set_ylabel("Actual Class Index", color=TEXT_MUTED, fontsize=9, labelpad=8)
    ax.tick_params(colors=TEXT_MUTED, labelsize=8.5)
    for spine in ax.spines.values():
        spine.set_visible(True)
        spine.set_color(BORDER_COLOR)
    fig.tight_layout()
    return fig
