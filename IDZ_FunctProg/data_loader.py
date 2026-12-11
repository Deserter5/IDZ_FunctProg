from dataclasses import dataclass
from itertools import starmap
from typing import Iterator

import pandas as pd
import yfinance as yf


@dataclass(frozen=True)
class MarketConfig:
    tickers: tuple[tuple[str, str], ...]
    start: str = "2015-01-01"
    end: str = "2025-04-13"


@dataclass(frozen=True)
class PricePoint:
    asset: str
    date: pd.Timestamp
    close: float


DEFAULT_CONFIG = MarketConfig(
    tickers=(
        ("IBM", "IBM"),
        ("S&P500", "^GSPC"),
        ("Dow30", "^DJI"),
        ("Gold", "GC=F"),
        ("CrudeOil", "CL=F"),
    ),
    start="2015-01-01",
    end="2025-04-13",
)


def load_financial_data(
    ticker: str = "AAPL",
    period: str = "2y",
    interval: str = "1d",
) -> pd.DataFrame:
    data = yf.download(
        ticker,
        period=period,
        interval=interval,
        auto_adjust=True,
        progress=False,
    )
    if data.empty:
        raise ValueError("Failed to download market data")
    if isinstance(data.columns, pd.MultiIndex):
        data.columns = data.columns.get_level_values(0)
    return data


def fetch_ticker_close(name: str, ticker: str, start: str, end: str) -> pd.Series:
    raw = yf.download(ticker, start=start, end=end, auto_adjust=True, progress=False)
    if raw.empty or "Close" not in raw:
        return pd.Series(dtype=float, name=name)
    close = raw["Close"]
    if isinstance(close, pd.DataFrame):
        close = close.iloc[:, 0]
    return close.rename(name)


def download_market_data(config: MarketConfig = DEFAULT_CONFIG) -> pd.DataFrame:
    series_iter = starmap(
        lambda name, ticker: fetch_ticker_close(name, ticker, config.start, config.end),
        config.tickers,
    )
    return pd.concat(list(series_iter), axis=1)


def iter_market_data(config: MarketConfig = DEFAULT_CONFIG) -> Iterator[PricePoint]:
    for name, ticker in config.tickers:
        close = fetch_ticker_close(name, ticker, config.start, config.end).dropna()
        for date, price in close.items():
            yield PricePoint(asset=name, date=date, close=float(price))