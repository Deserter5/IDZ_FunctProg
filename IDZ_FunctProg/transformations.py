from dataclasses import dataclass
from functools import reduce
from typing import Any, Callable, Iterable, Iterator

import numpy as np
import pandas as pd
from sklearn.preprocessing import minmax_scale

from data_loader import PricePoint


@dataclass(frozen=True)
class ReturnPoint:
    asset: str
    date: pd.Timestamp
    log_return: float


def pipe(initial_value: Any, *functions: Callable[[Any], Any]) -> Any:
    return reduce(lambda acc, fn: fn(acc), functions, initial_value)


def clean_data(data: pd.DataFrame) -> pd.DataFrame:
    return data.dropna().copy()


def normalize_data(data: pd.DataFrame) -> pd.DataFrame:
    if data.empty:
        return data.copy()
    scaled_values = minmax_scale(data.to_numpy(dtype=float), axis=0)
    return pd.DataFrame(scaled_values, index=data.index, columns=data.columns)


def get_descriptive_statistics(data: pd.DataFrame) -> pd.DataFrame:
    return data.describe().T.copy()


def compute_log_returns(data: pd.DataFrame) -> pd.DataFrame:
    return np.log(data / data.shift(1)).dropna()


def iter_log_returns(points: Iterable[PricePoint]) -> Iterator[ReturnPoint]:
    last_close: dict[str, float] = {}
    for point in points:
        prev = last_close.get(point.asset)
        if prev is not None and prev > 0:
            lr = float(np.log(point.close / prev))
            yield ReturnPoint(asset=point.asset, date=point.date, log_return=lr)
        last_close[point.asset] = point.close


def filter_returns_by_asset(
    returns: Iterable[ReturnPoint],
    asset_name: str,
) -> Iterator[ReturnPoint]:
    return filter(lambda item: item.asset == asset_name, returns)


def returns_to_dataframe(returns: Iterable[ReturnPoint]) -> pd.DataFrame:
    records = list(
        map(
            lambda r: {"Date": r.date, "Asset": r.asset, "LogReturn": r.log_return},
            returns,
        )
    )
    df = pd.DataFrame(records)
    if df.empty:
        return df
    return df.pivot(index="Date", columns="Asset", values="LogReturn").sort_index()