"""AeroSentinel CX — Executive Sentiment Telemetry & Predictive CSAT Terminal.

Formal-cyberpunk Apple frosted-glass Mirror Headbar dashboard for British
Airways passenger review intelligence: NLTK + TextBlob scoring, TF-IDF + Random
Forest prediction with confidence & token attribution, 5-topic LDA discovery,
and bulk CSV review scoring.
"""

from __future__ import annotations

import importlib.util
import json
import sys
import types
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st
from textblob import TextBlob

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def _load_repo_module(mod_name: str, rel_path: Path):
    """Load local repository module directly from disk, bypassing stale sys.modules or shadowing."""
    utils_dir = str((REPO_ROOT / "utils").resolve())
    pkg = sys.modules.get("utils")
    if pkg is None or list(getattr(pkg, "__path__", []) or []) != [utils_dir]:
        pkg = types.ModuleType("utils")
        pkg.__path__ = [utils_dir]
        sys.modules["utils"] = pkg
    expected = (REPO_ROOT / rel_path).resolve()
    spec = importlib.util.spec_from_file_location(mod_name, str(expected))
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load {mod_name} from {expected}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[mod_name] = module
    spec.loader.exec_module(module)
    return module


_dp = _load_repo_module("utils.data_processing", Path("utils/data_processing.py"))
_mdl = _load_repo_module("utils.modeling", Path("utils/modeling.py"))
_viz = _load_repo_module("utils.visualization", Path("utils/visualization.py"))

clean_text = _dp.clean_text
find_text_column = _dp.find_text_column
load_processed_dataset = _dp.load_processed_dataset
recommend_from_text = _mdl.recommend_from_text
plot_confusion_matrix = _viz.plot_confusion_matrix

if hasattr(_mdl, "predict_satisfaction_detailed"):
    predict_satisfaction_detailed = _mdl.predict_satisfaction_detailed
else:
    def predict_satisfaction_detailed(review_text: str, model_path=None, vectorizer_path=None):
        satisfaction, rec = _mdl.predict_satisfaction(review_text, model_path=model_path, vectorizer_path=vectorizer_path)
        return {
            "satisfaction": satisfaction,
            "raw_prediction": satisfaction,
            "confidence": 0.0,
            "class_probabilities": {},
            "recommendation": rec,
            "matched_triggers": [],
            "top_tokens": [],
            "cleaned_review": clean_text(review_text),
        }

DATA_DIR = REPO_ROOT / "data"
MODEL_DIR = REPO_ROOT / "models"
PLOTS_DIR = DATA_DIR / "plots"

APP_NAME = "AeroSentinel CX"
APP_TAGLINE = "British Airways · Predictive CSAT & Sentiment Telemetry"

SAMPLE_REVIEWS = {
    "Delayed Flight": "The flight was delayed for hours and the staff seemed stressed and uncommunicative.",
    "Friendly Crew": "Excellent service and the cabin crew were very friendly, attentive, and professional.",
    "Lost Baggage": "My luggage was lost and baggage handling at the airport was awful.",
}

CUSTOM_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=JetBrains+Mono:wght@400;500;600;700&family=Space+Grotesk:wght@500;600;700&display=swap');

:root {
    --bg: #050810;
    --surface: rgba(13, 19, 34, 0.72);
    --border-glass: rgba(0, 229, 255, 0.20);
    --border-subtle: rgba(255, 255, 255, 0.09);
    --text: #eef2f8;
    --muted: #8497b3;
    --cyan: #00e5ff;
    --emerald: #10e8a6;
    --amber: #f5a623;
    --crimson: #ff3b6b;
    --violet: #8b5cf6;
}

.stApp {
    background-color: var(--bg);
    background-image:
        linear-gradient(rgba(0, 229, 255, 0.025) 1px, transparent 1px),
        linear-gradient(90deg, rgba(0, 229, 255, 0.025) 1px, transparent 1px),
        radial-gradient(ellipse 65% 42% at 15% -5%, rgba(0, 229, 255, 0.11), transparent 62%),
        radial-gradient(ellipse 50% 35% at 88% 8%, rgba(139, 92, 246, 0.10), transparent 60%);
    background-size: 36px 36px, 36px 36px, 100% 100%, 100% 100%;
    color: var(--text);
    font-family: -apple-system, BlinkMacSystemFont, "SF Pro Text", "Inter", sans-serif;
}

header[data-testid="stHeader"] {
    background: transparent !important;
}

.block-container {
    padding-top: 1.05rem;
    padding-bottom: 3rem;
    max-width: 1360px;
}

/* Sticky Apple Frosted-Glass Mirror Headbar */
.as-headbar {
    position: sticky;
    top: 0.65rem;
    z-index: 99;
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 1rem;
    padding: 0.72rem 1.25rem;
    margin-bottom: 1.05rem;
    border-radius: 18px;
    background: linear-gradient(180deg, rgba(24, 34, 54, 0.62) 0%, rgba(10, 15, 28, 0.58) 100%);
    backdrop-filter: blur(26px) saturate(190%);
    -webkit-backdrop-filter: blur(26px) saturate(190%);
    border: 1px solid rgba(0, 229, 255, 0.25);
    box-shadow:
        inset 0 1px 0 rgba(255, 255, 255, 0.24),
        inset 0 -1px 0 rgba(0, 229, 255, 0.12),
        0 18px 42px rgba(0, 0, 0, 0.52);
    flex-wrap: wrap;
}

.as-brand {
    display: flex;
    align-items: center;
    gap: 0.75rem;
}

.as-mark {
    width: 30px;
    height: 30px;
    border-radius: 9px;
    background: linear-gradient(145deg, #00e5ff 0%, #10e8a6 100%);
    box-shadow: inset 0 1px 1px rgba(255, 255, 255, 0.55), 0 0 14px rgba(0, 229, 255, 0.42);
    display: inline-flex;
    align-items: center;
    justify-content: center;
    color: #050810;
    font-family: 'Space Grotesk', sans-serif;
    font-weight: 700;
    font-size: 0.9rem;
}

.as-name {
    font-family: 'Space Grotesk', sans-serif;
    font-size: 1.08rem;
    font-weight: 700;
    color: var(--text);
}

.as-sep { color: rgba(0, 229, 255, 0.42); }

.as-sub {
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.7rem;
    letter-spacing: 0.08em;
    text-transform: uppercase;
    color: var(--muted);
}

.as-pills {
    display: flex;
    align-items: center;
    gap: 0.45rem;
    flex-wrap: wrap;
}

.as-pill {
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.69rem;
    color: #d7e2f2;
    background: rgba(255, 255, 255, 0.05);
    border: 1px solid rgba(255, 255, 255, 0.12);
    border-radius: 999px;
    padding: 0.27rem 0.72rem;
}

.as-pill-live {
    color: var(--emerald);
    border-color: rgba(16, 232, 166, 0.36);
    background: rgba(16, 232, 166, 0.09);
}

/* Segmented Tabs */
.stTabs [data-baseweb="tab-list"] {
    gap: 0.25rem;
    background: rgba(13, 19, 34, 0.72);
    backdrop-filter: blur(18px);
    -webkit-backdrop-filter: blur(18px);
    border: 1px solid var(--border-subtle);
    border-radius: 12px;
    padding: 0.25rem;
    margin-bottom: 1.15rem;
    width: fit-content;
}

.stTabs [data-baseweb="tab"] {
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.75rem;
    letter-spacing: 0.05em;
    text-transform: uppercase;
    color: var(--muted);
    border-radius: 9px;
    padding: 0.44rem 1.05rem;
    border: 1px solid transparent !important;
    background: transparent;
}

.stTabs [aria-selected="true"] {
    color: var(--cyan) !important;
    background: rgba(0, 229, 255, 0.10) !important;
    border: 1px solid rgba(0, 229, 255, 0.35) !important;
    box-shadow: inset 0 1px 0 rgba(255, 255, 255, 0.12), 0 0 14px rgba(0, 229, 255, 0.12);
}

.stTabs [data-baseweb="tab-highlight"] {
    display: none;
}

/* Glass KPI & Section Cards */
.as-kpi {
    background: linear-gradient(180deg, rgba(16, 24, 42, 0.82) 0%, rgba(10, 14, 24, 0.92) 100%);
    backdrop-filter: blur(16px);
    border: 1px solid var(--border-subtle);
    border-left: 3px solid var(--accent, var(--cyan));
    border-radius: 12px;
    padding: 0.92rem 1.05rem;
    margin-bottom: 0.75rem;
}

.as-kpi-label {
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.67rem;
    letter-spacing: 0.10em;
    text-transform: uppercase;
    color: var(--muted);
}

.as-kpi-val {
    font-family: 'Space Grotesk', sans-serif;
    font-size: 1.55rem;
    font-weight: 700;
    color: var(--text);
    margin: 0.16rem 0;
}

.as-kpi-sub {
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.68rem;
    color: var(--accent, var(--cyan));
}

.as-section {
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.72rem;
    font-weight: 600;
    letter-spacing: 0.12em;
    text-transform: uppercase;
    color: var(--cyan);
    margin: 0.85rem 0 0.55rem 0;
    padding-bottom: 0.35rem;
    border-bottom: 1px solid var(--border-subtle);
}

.as-card {
    background: linear-gradient(180deg, rgba(16, 24, 42, 0.80) 0%, rgba(10, 14, 24, 0.92) 100%);
    backdrop-filter: blur(16px);
    border: 1px solid var(--border-subtle);
    border-radius: 12px;
    padding: 1rem 1.15rem;
    margin-bottom: 0.8rem;
}

.pred-card {
    background: linear-gradient(135deg, rgba(14, 22, 38, 0.92) 0%, rgba(18, 28, 48, 0.88) 100%);
    backdrop-filter: blur(18px);
    border: 1px solid var(--accent, var(--cyan));
    border-left: 4px solid var(--accent, var(--cyan));
    border-radius: 14px;
    padding: 1.2rem 1.35rem;
    box-shadow: 0 12px 32px rgba(0, 0, 0, 0.45);
    margin-top: 0.65rem;
}

.pred-eyebrow {
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.68rem;
    color: var(--muted);
    letter-spacing: 0.12em;
    text-transform: uppercase;
}

.pred-label {
    font-family: 'Space Grotesk', sans-serif;
    font-size: 1.7rem;
    font-weight: 700;
    color: var(--accent, var(--cyan));
    text-transform: uppercase;
    margin: 0.25rem 0 0.65rem 0;
}

.as-chip {
    display: inline-block;
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.69rem;
    color: #dbeafe;
    background: rgba(0, 229, 255, 0.10);
    border: 1px solid rgba(0, 229, 255, 0.30);
    border-radius: 999px;
    padding: 0.16rem 0.58rem;
    margin: 0.2rem 0.28rem 0 0;
}

.signal-wrap { margin-top: 0.7rem; }

.signal-meta {
    display: flex;
    justify-content: space-between;
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.69rem;
    color: var(--muted);
    margin-bottom: 0.24rem;
}

.signal-track {
    width: 100%;
    height: 7px;
    border-radius: 999px;
    background: #14223a;
    overflow: hidden;
}

.signal-fill {
    height: 100%;
    border-radius: 999px;
    background: var(--bar-color, var(--cyan));
}

.stButton > button, .stDownloadButton > button {
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.75rem;
    letter-spacing: 0.04em;
    border-radius: 10px;
    border: 1px solid rgba(255, 255, 255, 0.14);
    background: rgba(255, 255, 255, 0.05);
    color: var(--text);
    padding: 0.46rem 0.92rem;
    transition: all 0.16s ease;
}

.stButton > button:hover, .stDownloadButton > button:hover {
    background: rgba(0, 229, 255, 0.12);
    border-color: rgba(0, 229, 255, 0.48);
    color: #ffffff;
}

.stButton > button[kind="primary"] {
    background: linear-gradient(135deg, #00e5ff 0%, #0ea5e9 100%);
    border-color: #00e5ff;
    color: #050810;
    font-weight: 600;
}

.stTextArea textarea, .stTextInput input {
    background-color: rgba(10, 16, 30, 0.90) !important;
    border: 1px solid rgba(255, 255, 255, 0.14) !important;
    border-radius: 11px !important;
    color: var(--text) !important;
}

[data-testid="stImage"] img {
    border-radius: 12px;
    border: 1px solid rgba(255, 255, 255, 0.10);
}

.cyber-footer {
    margin-top: 2rem;
    padding-top: 0.9rem;
    border-top: 1px solid var(--border-subtle);
    display: flex;
    justify-content: space-between;
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.68rem;
    color: var(--muted);
    letter-spacing: 0.07em;
    flex-wrap: wrap;
    gap: 0.5rem;
}
</style>
"""


@st.cache_data
def load_dashboard_data() -> tuple[pd.DataFrame, dict, list[dict]]:
    df = load_processed_dataset()
    metrics: dict = {}
    metrics_path = MODEL_DIR / "metrics.json"
    if metrics_path.exists():
        metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
    lda_topics: list[dict] = []
    lda_path = MODEL_DIR / "lda_topics.json"
    if lda_path.exists():
        lda_topics = json.loads(lda_path.read_text(encoding="utf-8"))
    return df, metrics, lda_topics


def render_kpi(label: str, value: str, sub: str, accent: str = "#00e5ff") -> None:
    st.markdown(
        f"""
        <div class="as-kpi" style="--accent: {accent};">
            <div class="as-kpi-label">{label}</div>
            <div class="as-kpi-val">{value}</div>
            <div class="as-kpi-sub">{sub}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def _satisfaction_accent(label: str) -> str:
    low = label.lower()
    if "dissatisfied" in low or "negative" in low:
        return "#ff3b6b"
    if "satisfied" in low or "positive" in low:
        return "#10e8a6"
    return "#f5a623"


def _set_sample_review(text: str) -> None:
    st.session_state["review_input"] = text


def main() -> None:
    st.set_page_config(
        page_title=f"{APP_NAME} · Predictive Customer Satisfaction",
        layout="wide",
        initial_sidebar_state="collapsed",
    )
    st.markdown(CUSTOM_CSS, unsafe_allow_html=True)

    df, metrics, lda_topics = load_dashboard_data()
    model_ok = (MODEL_DIR / "model.pkl").exists() and (MODEL_DIR / "vectorizer.pkl").exists()
    cv_mean = metrics.get("sentiment_cv_mean")
    cv_badge = f"CV {cv_mean * 100:.1f}%" if cv_mean is not None else "RF + LDA"

    # Sticky Apple Frosted-Glass Mirror Headbar
    st.markdown(
        f"""
        <div class="as-headbar">
            <div class="as-brand">
                <span class="as-mark">A</span>
                <span class="as-name">{APP_NAME}</span>
                <span class="as-sep">/</span>
                <span class="as-sub">{APP_TAGLINE}</span>
            </div>
            <div class="as-pills">
                <span class="as-pill">{len(df)} Reviews</span>
                <span class="as-pill">5 LDA Clusters</span>
                <span class="as-pill">{cv_badge}</span>
                <span class="as-pill as-pill-live">{"Model Armed" if model_ok else "Model Offline"}</span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # Compact inline Telemetry Filters
    available_sentiments = sorted(df["Sentiment"].dropna().unique().tolist())
    with st.expander("Cohort Telemetry Filters", expanded=False):
        f1, f2 = st.columns([2, 1.5])
        with f1:
            selected_sentiments = st.multiselect(
                "Sentiment Class",
                options=available_sentiments,
                default=available_sentiments,
            )
        with f2:
            rating_range: tuple[int, int] | None = None
            if "rating" in df.columns:
                min_r, max_r = int(df["rating"].min()), int(df["rating"].max())
                if min_r < max_r:
                    rating_range = st.slider("Rating Range (Stars)", min_r, max_r, (min_r, max_r))

    filtered_df = df.copy()
    filtered_df = filtered_df[filtered_df["Sentiment"].isin(selected_sentiments)] if selected_sentiments else filtered_df.iloc[0:0]
    if rating_range and "rating" in filtered_df.columns:
        filtered_df = filtered_df[(filtered_df["rating"] >= rating_range[0]) & (filtered_df["rating"] <= rating_range[1])]

    # KPI Row
    total_count = len(filtered_df)
    pos_count = int((filtered_df["Sentiment"] == "Positive").sum()) if total_count else 0
    neg_count = int((filtered_df["Sentiment"] == "Negative").sum()) if total_count else 0
    pos_pct = (pos_count / total_count * 100) if total_count else 0.0
    neg_pct = (neg_count / total_count * 100) if total_count else 0.0
    avg_polarity = float(filtered_df["Polarity"].mean()) if total_count else 0.0
    avg_rating = float(filtered_df["rating"].mean()) if (total_count and "rating" in filtered_df.columns) else None

    k_cols = st.columns(5)
    with k_cols[0]:
        render_kpi("Active Records", f"{total_count}", f"of {len(df)} total reviews", "#00e5ff")
    with k_cols[1]:
        render_kpi("Positive Share", f"{pos_pct:.1f}%", f"{pos_count} positive signals", "#10e8a6")
    with k_cols[2]:
        render_kpi("Negative Share", f"{neg_pct:.1f}%", f"{neg_count} risk alerts", "#ff3b6b")
    with k_cols[3]:
        render_kpi("Mean Polarity", f"{avg_polarity:+.3f}", "range [-1.00, +1.00]", "#f5a623")
    with k_cols[4]:
        if avg_rating is not None:
            render_kpi("Avg Rating", f"{avg_rating:.2f} / 5", "customer score index", "#8b5cf6")
        else:
            render_kpi("Sentiment CV", f"{(cv_mean or 0.0):.1%}", "stratified validation", "#8b5cf6")

    tab_overview, tab_predict, tab_topics, tab_ledger, tab_diagnostics = st.tabs(
        [
            "Telemetry Overview",
            "Predictive Engine",
            "Topic Intelligence",
            "Data Ledger",
            "Model Diagnostics",
        ]
    )

    with tab_overview:
        st.markdown("<div class='as-section'>Visual Sentiment & Distribution Telemetry</div>", unsafe_allow_html=True)
        chart_col_left, chart_col_right = st.columns(2)
        with chart_col_left:
            pie_path = PLOTS_DIR / "sentiment_pie.png"
            if pie_path.exists():
                st.image(str(pie_path), width="stretch")
            topic_path = PLOTS_DIR / "topic_distribution.png"
            if topic_path.exists():
                st.image(str(topic_path), width="stretch")
        with chart_col_right:
            rating_path = PLOTS_DIR / "rating_histogram.png"
            if rating_path.exists():
                st.image(str(rating_path), width="stretch")
            freq_path = PLOTS_DIR / "word_frequency.png"
            if freq_path.exists():
                st.image(str(freq_path), width="stretch")

    with tab_predict:
        st.markdown("<div class='as-section'>Real-Time CSAT & Explainable Inference Terminal</div>", unsafe_allow_html=True)
        if "review_input" not in st.session_state:
            st.session_state["review_input"] = ""

        sample_cols = st.columns(len(SAMPLE_REVIEWS))
        for col, (label, sample_text) in zip(sample_cols, SAMPLE_REVIEWS.items()):
            with col:
                st.button(
                    f"Load: {label}",
                    width="stretch",
                    on_click=_set_sample_review,
                    args=(sample_text,),
                )

        review_text = st.text_area(
            "Passenger Review Payload",
            key="review_input",
            height=120,
            placeholder="Paste or type a British Airways passenger review for real-time CSAT classification...",
        )

        if st.button("Execute Prediction", type="primary"):
            if not review_text.strip():
                st.warning("Input payload is empty. Enter a review or load a sample above.")
            else:
                detail = predict_satisfaction_detailed(review_text)
                satisfaction = str(detail["satisfaction"])
                recommendation = str(detail["recommendation"])
                confidence = float(detail["confidence"])
                cleaned = str(detail["cleaned_review"])
                blob_sentiment = TextBlob(cleaned).sentiment
                polarity_val = float(blob_sentiment.polarity)
                subjectivity_val = float(blob_sentiment.subjectivity)
                polarity_pct = int(round((polarity_val + 1.0) / 2.0 * 100))
                conf_pct = int(round(confidence * 100))
                accent = _satisfaction_accent(satisfaction)

                token_chips = "".join(
                    f"<span class='as-chip'>{tok} ({wt:.2f})</span>" for tok, wt in detail["top_tokens"]
                ) or "<span class='as-chip'>no vocabulary overlap</span>"
                trig_chips = "".join(
                    f"<span class='as-chip' style='border-color:rgba(16,232,166,0.35);color:#10e8a6;'>{t}</span>"
                    for t in detail["matched_triggers"]
                ) or "<span class='as-chip'>general baseline</span>"

                st.markdown(
                    f"""
                    <div class="pred-card" style="--accent: {accent};">
                        <div class="pred-eyebrow">PREDICTION COMPLETE · RANDOM FOREST ({conf_pct}% CONFIDENCE) + TEXTBLOB</div>
                        <div class="pred-label">{satisfaction} &nbsp;<span style="font-size:1.05rem;color:#eef2f8;">({conf_pct}% confidence)</span></div>
                        <div class="as-card" style="margin:0.4rem 0 0.7rem 0;padding:0.75rem 0.95rem;">
                            <div class="pred-eyebrow" style="color:#00e5ff;">RECOMMENDED OPERATIONAL ACTION</div>
                            <div style="font-size:1rem;font-weight:600;color:#eef2f8;margin-top:0.2rem;">{recommendation}</div>
                        </div>
                        <div class="signal-wrap">
                            <div class="signal-meta"><span>MODEL CONFIDENCE</span><span>{confidence:.1%}</span></div>
                            <div class="signal-track"><div class="signal-fill" style="width:{conf_pct}%;--bar-color:{accent};"></div></div>
                        </div>
                        <div class="signal-wrap">
                            <div class="signal-meta"><span>TEXTBLOB POLARITY</span><span>{polarity_val:+.3f} (subjectivity {subjectivity_val:.2f})</span></div>
                            <div class="signal-track"><div class="signal-fill" style="width:{polarity_pct}%;--bar-color:#00e5ff;"></div></div>
                        </div>
                        <div style="margin-top:0.8rem;">
                            <div class="pred-eyebrow">TOP TF-IDF INFLUENCE TOKENS</div>
                            <div>{token_chips}</div>
                        </div>
                        <div style="margin-top:0.55rem;">
                            <div class="pred-eyebrow">MATCHED ACTION TRIGGERS</div>
                            <div>{trig_chips}</div>
                        </div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

        # Batch CSV Review Scoring
        st.markdown("<div class='as-section'>Batch Review CSV Scoring</div>", unsafe_allow_html=True)
        b_col1, b_col2 = st.columns([2, 1])
        with b_col1:
            up_csv = st.file_uploader("Upload CSV with a 'review' text column", type=["csv"])
        with b_col2:
            st.markdown("<div style='height:1.65rem;'></div>", unsafe_allow_html=True)
            use_sample_batch = st.button("Score Bundled Reviews CSV", width="stretch")

        batch_df = None
        if up_csv is not None:
            batch_df = pd.read_csv(up_csv)
        elif use_sample_batch and (DATA_DIR / "reviews.csv").exists():
            batch_df = pd.read_csv(DATA_DIR / "reviews.csv")

        if batch_df is not None:
            try:
                text_col = find_text_column(batch_df)
                rows = []
                for txt in batch_df[text_col].astype(str):
                    d = predict_satisfaction_detailed(txt)
                    pol = float(TextBlob(str(d["cleaned_review"])).sentiment.polarity)
                    rows.append(
                        {
                            "Review": txt[:95] + ("..." if len(txt) > 95 else ""),
                            "Predicted CSAT": d["satisfaction"],
                            "Confidence": round(float(d["confidence"]) * 100, 1),
                            "Polarity": round(pol, 3),
                            "Recommended Action": recommend_from_text(txt),
                        }
                    )
                scored_df = pd.DataFrame(rows)
                st.dataframe(scored_df, width="stretch", hide_index=True)
                st.download_button(
                    "Export Scored Reviews CSV",
                    data=scored_df.to_csv(index=False).encode("utf-8"),
                    file_name="aerosentinel_batch_scored.csv",
                    mime="text/csv",
                )
            except Exception as exc:
                st.error(f"Could not score batch CSV: {exc}")

    with tab_topics:
        st.markdown("<div class='as-section'>LDA Topic Clusters & Action Mapping</div>", unsafe_allow_html=True)
        if lda_topics:
            topic_meta_df = pd.DataFrame(
                [
                    {
                        "Topic ID": f"Topic {t['topic_id']}",
                        "Top Vocabulary Terms": ", ".join(t["keywords"]),
                        "Primary Recommendation": t["recommendation"],
                    }
                    for t in lda_topics
                ]
            )
            st.dataframe(topic_meta_df, width="stretch", hide_index=True)

        if "Topic" in filtered_df.columns and not filtered_df.empty:
            selected_topic = st.selectbox(
                "Inspect reviews in topic cluster",
                options=sorted(filtered_df["Topic"].unique().tolist()),
                format_func=lambda t: f"Topic {int(t)}",
            )
            topic_subset = filtered_df[filtered_df["Topic"] == selected_topic]
            display_cols = [c for c in ["review", "rating", "Sentiment", "Polarity", "Recommendation"] if c in topic_subset.columns]
            st.dataframe(topic_subset[display_cols], width="stretch", hide_index=True)
        else:
            st.info("No topic records match the active filter selection.")

    with tab_ledger:
        st.markdown("<div class='as-section'>Processed Review Ledger</div>", unsafe_allow_html=True)
        search_query = st.text_input("Filter reviews by keyword", placeholder="e.g. delayed, baggage, crew, meal...")
        ledger_df = filtered_df.copy()
        if search_query.strip():
            mask = ledger_df["review"].astype(str).str.contains(search_query.strip(), case=False, na=False)
            ledger_df = ledger_df[mask]
        st.dataframe(ledger_df, width="stretch", hide_index=True)
        st.download_button(
            "Export Filtered CSV",
            data=ledger_df.to_csv(index=False).encode("utf-8"),
            file_name="aerosentinel_cx_filtered_reviews.csv",
            mime="text/csv",
        )

    with tab_diagnostics:
        st.markdown("<div class='as-section'>3-Class Sentiment Validation & 5-Star Diagnostics</div>", unsafe_allow_html=True)
        if metrics:
            s_acc = metrics.get("sentiment_accuracy", 0.0)
            s_f1 = metrics.get("sentiment_f1", 0.0)
            s_cv = metrics.get("sentiment_cv_mean", 0.0)
            s_std = metrics.get("sentiment_cv_std", 0.0)
            folds = metrics.get("sentiment_cv_folds", 5)

            m_cols = st.columns(4)
            with m_cols[0]:
                render_kpi("Sentiment Holdout Acc", f"{s_acc:.1%}", "3-class test split", "#10e8a6")
            with m_cols[1]:
                render_kpi("Stratified CV Mean", f"{s_cv:.1%}", f"{folds}-fold (+/- {s_std:.1%})", "#00e5ff")
            with m_cols[2]:
                render_kpi("Sentiment Weighted F1", f"{s_f1:.4f}", "Positive / Neutral / Neg", "#8b5cf6")
            with m_cols[3]:
                render_kpi("5-Star Holdout Acc", f"{metrics.get('accuracy', 0):.4f}", f"{metrics.get('total_samples', len(df))} total rows", "#f5a623")

            cm_sent = metrics.get("sentiment_confusion_matrix") or metrics.get("confusion_matrix")
            if cm_sent:
                cm_col, info_col = st.columns([1.2, 1])
                with cm_col:
                    fig = plot_confusion_matrix(cm_sent)
                    st.pyplot(fig, width="stretch")
                with info_col:
                    st.markdown(
                        f"""
                        <div class="as-card">
                            <div class="pred-eyebrow">DIAGNOSTIC TELEMETRY SUMMARY</div>
                            <p style="color:#eef2f8;font-size:0.88rem;margin-top:0.5rem;">
                                <strong>Why two views?</strong> With <code>{metrics.get('total_samples', len(df))}</code> curated sample reviews across 5 star bins, each fine-grained test bin holds only ~1 record. Evaluating <strong>3-class Sentiment (Positive / Neutral / Negative)</strong> with <strong>{folds}-fold stratified CV</strong> yields a realistic generalization benchmark (<code>{s_cv:.1%}</code> mean accuracy).
                            </p>
                            <p style="color:#8497b3;font-size:0.82rem;margin-bottom:0;">
                                Re-run <code>python pipeline.py</code> to refresh serialized Joblib artifacts, <code>models/metrics.json</code>, and <code>models/lda_topics.json</code>.
                            </p>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )
        else:
            st.info("No stored metrics found. Run `python pipeline.py` to generate model diagnostics.")

    st.markdown(
        f"""
        <div class="cyber-footer">
            <span>{APP_NAME.upper()} // BRITISH AIRWAYS SENTIMENT INTELLIGENCE</span>
            <span>NLP: NLTK · TEXTBLOB · LDA &nbsp;|&nbsp; ML: SCIKIT-LEARN RANDOM FOREST · APPLE GLASS UI</span>
        </div>
        """,
        unsafe_allow_html=True,
    )


if __name__ == "__main__":
    main()
