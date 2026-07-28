"""Notebook-style analysis script for exploratory review analysis."""

from __future__ import annotations

import pandas as pd

from utils.data_processing import load_dataset


def main() -> None:
    """Load the dataset and print a quick preview."""
    df = load_dataset()
    print(df.head())
    print(df["review"].head().tolist())


if __name__ == "__main__":
    main()
