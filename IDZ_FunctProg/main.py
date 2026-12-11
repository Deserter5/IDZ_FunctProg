from itertools import islice
from typing import Any

import matplotlib.pyplot as plt
import pandas as pd

from data_loader import DEFAULT_CONFIG, download_market_data, iter_market_data
from datasets import DatasetConfig, prepare_datasets
from transformations import (
    clean_data,
    compute_log_returns,
    filter_returns_by_asset,
    get_descriptive_statistics,
    iter_log_returns,
    normalize_data,
    pipe,
    returns_to_dataframe,
)


def display_section(title: str, content: Any) -> None:
    print(f"\n=== {title} ===")
    print(content)


def build_line_plot(df: pd.DataFrame, title: str, ylabel: str) -> plt.Figure:
    fig, ax = plt.subplots(figsize=(11, 5))
    for col in df.columns:
        ax.plot(df.index, df[col], label=str(col))
    ax.set_title(title)
    ax.set_xlabel("Date")
    ax.set_ylabel(ylabel)
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    return fig


def run_application() -> None:
    raw_df = download_market_data(DEFAULT_CONFIG)
    cleaned_df = clean_data(raw_df)
    normalized_df = pipe(raw_df, clean_data, normalize_data)
    stats_df = pipe(raw_df, clean_data, get_descriptive_statistics)
    log_returns_df = pipe(raw_df, clean_data, compute_log_returns)

    dataset_config = DatasetConfig(
        window_size=10,
        forecast_horizon=3,
        target_column="IBM",
    )
    univariate_batch, multivariate_batch = prepare_datasets(normalized_df, dataset_config)

    display_section("Cleaned Data Head", cleaned_df.head())
    display_section("Normalized Data Head", normalized_df.head())
    display_section("Descriptive Statistics", stats_df)
    display_section("Log Returns Head", log_returns_df.head())
    display_section(
        "Univariate Dataset Shapes",
        (univariate_batch.features.shape, univariate_batch.targets.shape),
    )
    display_section(
        "Multivariate Dataset Shapes",
        (multivariate_batch.features.shape, multivariate_batch.targets.shape),
    )

    first_10_returns = list(islice(iter_log_returns(iter_market_data(DEFAULT_CONFIG)), 10))
    ibm_returns_sample = list(
        islice(filter_returns_by_asset(iter_log_returns(iter_market_data(DEFAULT_CONFIG)), "IBM"), 5)
    )
    stream_returns_df = returns_to_dataframe(iter_log_returns(iter_market_data(DEFAULT_CONFIG)))

    display_section("First 10 Stream ReturnPoints", first_10_returns)
    display_section("First 5 IBM Stream ReturnPoints", ibm_returns_sample)
    display_section("Stream Returns DataFrame Head", stream_returns_df.head())

    build_line_plot(cleaned_df, "Asset Close Prices", "Price (USD)")
    build_line_plot(normalized_df, "Normalized Asset Prices", "Scaled Value")
    build_line_plot(log_returns_df, "Asset Log Returns", "Log Return")
    plt.show()


if __name__ == "__main__":
    run_application()