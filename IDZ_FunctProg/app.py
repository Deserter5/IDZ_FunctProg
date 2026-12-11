import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

from data_loader import DEFAULT_CONFIG, MarketConfig, download_market_data, load_financial_data
from datasets import DatasetConfig, prepare_datasets
from transformations import (
    clean_data,
    compute_log_returns,
    get_descriptive_statistics,
    normalize_data,
    pipe,
)


ALL_TICKERS = dict(DEFAULT_CONFIG.tickers)


def create_matplotlib_figure(df: pd.DataFrame, title: str, ylabel: str) -> plt.Figure:
    fig, ax = plt.subplots(figsize=(10, 4))
    for col in df.columns:
        ax.plot(df.index, df[col], label=str(col))
    ax.set_title(title)
    ax.set_xlabel("Date")
    ax.set_ylabel(ylabel)
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    return fig


@st.cache_data(show_spinner=False)
def cached_single_ticker(ticker: str, period: str, interval: str) -> pd.DataFrame:
    return load_financial_data(ticker=ticker, period=period, interval=interval)


@st.cache_data(show_spinner=False)
def cached_portfolio(selected_names: tuple[str, ...], start: str, end: str) -> pd.DataFrame:
    config = MarketConfig(
        tickers=tuple((name, ALL_TICKERS[name]) for name in selected_names),
        start=start,
        end=end,
    )
    return download_market_data(config)


def main() -> None:
    st.set_page_config(page_title="Financial Analysis", layout="wide")
    st.title("Financial Time Series Analysis")

    with st.sidebar:
        st.header("Settings")
        mode = st.radio("Mode", options=["Multi-Asset Portfolio", "Single Ticker"])
        window_size = st.slider("Window Size", min_value=2, max_value=60, value=10)
        forecast_horizon = st.slider("Forecast Horizon", min_value=1, max_value=30, value=3)

    if mode == "Single Ticker":
        col_a, col_b, col_c = st.columns(3)
        ticker = col_a.text_input("Ticker Symbol", value="AAPL")
        period = col_b.selectbox("Period", options=["1y", "2y", "6mo", "3mo", "5d"], index=1)
        interval = col_c.selectbox("Interval", options=["1d", "1wk", "1h"], index=0)
        with st.spinner("Loading data..."):
            raw_df = cached_single_ticker(ticker.strip().upper(), period, interval)
        target_col = "Close"
    else:
        selected_names = st.multiselect(
            "Select Assets",
            options=list(ALL_TICKERS.keys()),
            default=list(ALL_TICKERS.keys()),
        )
        if not selected_names:
            st.warning("Select at least one asset.")
            return
        with st.spinner("Loading portfolio data..."):
            raw_df = cached_portfolio(
                tuple(selected_names),
                DEFAULT_CONFIG.start,
                DEFAULT_CONFIG.end,
            )
        target_col = selected_names[0]

    cleaned_df = clean_data(raw_df)
    normalized_df = pipe(raw_df, clean_data, normalize_data)
    stats_df = pipe(raw_df, clean_data, get_descriptive_statistics)
    log_returns_df = pipe(raw_df, clean_data, compute_log_returns)

    st.subheader("Raw Data")
    st.dataframe(raw_df.head(20), use_container_width=True)

    col1, col2 = st.columns(2)
    with col1:
        st.subheader("Cleaned Data")
        st.dataframe(cleaned_df.head(15), use_container_width=True)
    with col2:
        st.subheader("Normalized Data [0, 1]")
        st.dataframe(normalized_df.head(15), use_container_width=True)

    st.subheader("Descriptive Statistics")
    st.dataframe(stats_df, use_container_width=True)

    st.subheader("Charts")
    fig_prices = create_matplotlib_figure(cleaned_df, "Cleaned Close Prices", "Price")
    st.pyplot(fig_prices)
    plt.close(fig_prices)

    fig_norm = create_matplotlib_figure(normalized_df, "Normalized Data [0, 1]", "Scaled Value")
    st.pyplot(fig_norm)
    plt.close(fig_norm)

    fig_ret = create_matplotlib_figure(log_returns_df, "Log Returns", "Log Return")
    st.pyplot(fig_ret)
    plt.close(fig_ret)

    st.subheader("Dataset Preparation")
    selected_target = st.selectbox(
        "Target Column",
        options=list(normalized_df.columns),
        index=list(normalized_df.columns).index(target_col),
    )
    dataset_config = DatasetConfig(
        window_size=window_size,
        forecast_horizon=forecast_horizon,
        target_column=selected_target,
    )
    univariate_batch, multivariate_batch = prepare_datasets(normalized_df, dataset_config)

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Univariate X", str(univariate_batch.features.shape))
    m2.metric("Univariate y", str(univariate_batch.targets.shape))
    m3.metric("Multivariate X", str(multivariate_batch.features.shape))
    m4.metric("Multivariate y", str(multivariate_batch.targets.shape))


if __name__ == "__main__":
    main()