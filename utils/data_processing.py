"""Data loading, cleaning, and sentiment analysis utilities."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Dict

import pandas as pd
from textblob import TextBlob
import nltk
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize

REPO_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = REPO_ROOT / "data"
MODEL_DIR = REPO_ROOT / "models"


def ensure_nltk_resources() -> None:
    """Download required NLTK resources when unavailable."""
    try:
        stopwords.words("english")
    except LookupError:
        nltk.download("stopwords", quiet=True)

    try:
        word_tokenize("test sentence")
    except LookupError:
        nltk.download("punkt", quiet=True)
        nltk.download("punkt_tab", quiet=True)



def detect_encoding(file_path: Path) -> str:
    """Read a CSV using UTF-8, falling back to a common Windows encoding."""
    try:
        with file_path.open("r", encoding="utf-8") as handle:
            handle.read(100)
        return "utf-8"
    except UnicodeDecodeError:
        return "cp1252"



def find_text_column(df: pd.DataFrame) -> str:
    """Find the review column in a dataframe using a case-insensitive match."""
    for column in df.columns:
        if "review" in column.lower():
            return column
    raise ValueError("No review-like column found in the dataset.")



def load_dataset(file_path: Path | None = None) -> pd.DataFrame:
    """Load the review dataset and return a dataframe."""
    data_path = file_path or DATA_DIR / "reviews.csv"
    if not data_path.exists():
        raise FileNotFoundError(f"Dataset not found at {data_path}")

    encoding = detect_encoding(data_path)
    df = pd.read_csv(data_path, encoding=encoding)
    text_column = find_text_column(df)
    if text_column != "review":
        df = df.rename(columns={text_column: "review"})
    return df



def summarize_dataset(df: pd.DataFrame) -> Dict[str, object]:
    """Print a concise summary of the dataset and return it as a dict."""
    summary = {
        "rows": df.shape[0],
        "columns": df.shape[1],
        "column_names": list(df.columns),
        "missing_values": df.isna().sum().to_dict(),
        "duplicate_rows": int(df.duplicated().sum()),
    }

    print(f"Number of rows: {summary['rows']}")
    print(f"Number of columns: {summary['columns']}")
    print("Column names:")
    for name in summary["column_names"]:
        print(f"- {name}")
    print("Missing values:")
    for key, value in summary["missing_values"].items():
        print(f"- {key}: {value}")
    print(f"Duplicate rows: {summary['duplicate_rows']}")
    return summary



def clean_text(text: str) -> str:
    """Lowercase, remove punctuation, numbers, URLs, and stopwords from a review."""
    text = str(text).lower()
    text = re.sub(r"https?://\S+|www\.\S+", " ", text)
    text = re.sub(r"[^a-z\s]", " ", text)
    text = re.sub(r"\b\d+\b", " ", text)
    text = re.sub(r"\s+", " ", text).strip()

    tokens = word_tokenize(text)
    stop_words = set(stopwords.words("english"))
    tokens = [token for token in tokens if token not in stop_words and token.isalpha()]
    return " ".join(tokens)



def clean_dataset(df: pd.DataFrame, text_column: str = "review") -> pd.DataFrame:
    """Remove duplicates and missing values, then create a cleaned review column."""
    ensure_nltk_resources()
    cleaned = df.copy()
    cleaned = cleaned.drop_duplicates().reset_index(drop=True)
    cleaned = cleaned.dropna(subset=[text_column]).reset_index(drop=True)
    cleaned[text_column] = cleaned[text_column].astype(str)
    cleaned["clean_review"] = cleaned[text_column].apply(clean_text)
    cleaned.to_csv(DATA_DIR / "cleaned_reviews.csv", index=False)
    return cleaned



def analyze_sentiment(df: pd.DataFrame) -> pd.DataFrame:
    """Add polarity, subjectivity, and sentiment columns using TextBlob."""
    if "clean_review" not in df.columns:
        raise ValueError("The dataframe must contain a clean_review column before sentiment analysis.")

    def get_sentiment_label(text: str) -> str:
        polarity = TextBlob(text).sentiment.polarity
        if polarity > 0.1:
            return "Positive"
        if polarity < -0.1:
            return "Negative"
        return "Neutral"

    df = df.copy()
    df["Polarity"] = df["clean_review"].apply(lambda x: TextBlob(x).sentiment.polarity)
    df["Subjectivity"] = df["clean_review"].apply(lambda x: TextBlob(x).sentiment.subjectivity)
    df["Sentiment"] = df["clean_review"].apply(get_sentiment_label)
    df.to_csv(DATA_DIR / "cleaned_reviews.csv", index=False)
    return df



def load_processed_dataset() -> pd.DataFrame:
    """Load the saved cleaned dataset."""
    return pd.read_csv(DATA_DIR / "cleaned_reviews.csv")
