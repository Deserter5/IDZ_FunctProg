from dataclasses import dataclass
from itertools import islice
from typing import Iterator

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class DatasetConfig:
    window_size: int
    forecast_horizon: int
    target_column: str


@dataclass(frozen=True)
class DatasetBatch:
    features: np.ndarray
    targets: np.ndarray


def iter_windows(
    data: np.ndarray,
    window_size: int,
    forecast_horizon: int,
) -> Iterator[tuple[np.ndarray, np.ndarray]]:
    total_len = len(data)
    limit = total_len - window_size - forecast_horizon + 1
    if limit <= 0:
        return
    for i in islice(range(total_len), limit):
        x_window = data[i : i + window_size]
        y_window = data[i + window_size : i + window_size + forecast_horizon]
        yield x_window, y_window


def create_univariate_dataset(
    data: pd.DataFrame,
    target_column: str,
    window_size: int = 10,
    forecast_horizon: int = 3,
) -> DatasetBatch:
    values = data[target_column].to_numpy(dtype=float)
    pairs = tuple(iter_windows(values, window_size, forecast_horizon))
    if not pairs:
        return DatasetBatch(
            features=np.empty((0, window_size), dtype=float),
            targets=np.empty((0, forecast_horizon), dtype=float),
        )
    x_items, y_items = zip(*pairs)
    return DatasetBatch(features=np.array(x_items), targets=np.array(y_items))


def create_multivariate_dataset(
    data: pd.DataFrame,
    target_column: str,
    window_size: int = 10,
    forecast_horizon: int = 3,
) -> DatasetBatch:
    values = data.to_numpy(dtype=float)
    target_idx = data.columns.get_loc(target_column)
    pairs = tuple(
        (x_win, y_win[:, target_idx])
        for x_win, y_win in iter_windows(values, window_size, forecast_horizon)
    )
    if not pairs:
        return DatasetBatch(
            features=np.empty((0, window_size, data.shape[1]), dtype=float),
            targets=np.empty((0, forecast_horizon), dtype=float),
        )
    x_items, y_items = zip(*pairs)
    return DatasetBatch(features=np.array(x_items), targets=np.array(y_items))


def prepare_datasets(
    data: pd.DataFrame,
    config: DatasetConfig,
) -> tuple[DatasetBatch, DatasetBatch]:
    univariate = create_univariate_dataset(
        data,
        target_column=config.target_column,
        window_size=config.window_size,
        forecast_horizon=config.forecast_horizon,
    )
    multivariate = create_multivariate_dataset(
        data,
        target_column=config.target_column,
        window_size=config.window_size,
        forecast_horizon=config.forecast_horizon,
    )
    return univariate, multivariate