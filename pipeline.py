"""Main pipeline script for training and preparing the British Airways review analysis project."""

from __future__ import annotations

from pathlib import Path

from utils.data_processing import analyze_sentiment, clean_dataset, load_dataset, summarize_dataset
from utils.modeling import run_topic_modeling, train_and_evaluate
from utils.visualization import save_visualizations



def main() -> None:
    """Run the complete workflow from raw data to trained artifacts."""
    data_path = Path("data/reviews.csv")
    df = load_dataset(data_path)
    summarize_dataset(df)

    cleaned_df = clean_dataset(df)
    cleaned_df = analyze_sentiment(cleaned_df)
    train_and_evaluate(cleaned_df)
    cleaned_df = run_topic_modeling(cleaned_df)
    save_visualizations(cleaned_df)

    print("Pipeline completed successfully.")


if __name__ == "__main__":
    main()
