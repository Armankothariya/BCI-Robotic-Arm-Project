"""
timeseries_loader.py
=====================

Phase-2 helper for loading **raw EEG** and returning windowed segments:

    X_windows: (batch, channels, time)
    y_windows: (batch,)

This module:
  - Reuses `modules.data_loader.DatasetLoader` for all dataset/config logic.
  - Reuses `modules.preprocessing.sliding_window_segment_trials` for windowing.
  - Does **not** duplicate any low-level loading or preprocessing logic.
"""

from __future__ import annotations

from typing import Tuple, Union

import numpy as np

from .data_loader import DatasetLoader
from .preprocessing import sliding_window_segment_trials


def load_windowed_eeg(
    config: Union[str, dict] = "config.yaml",
    *,
    window_size: int,
    overlap: float = 0.5,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Load raw EEG using DatasetLoader (timeseries mode) and return windowed segments.

    This function is intended for Phase-2 deep learning / time-series models.

    Args:
        config:
            - Path to a YAML config file (e.g., "config.yaml"), OR
            - Already-parsed config dictionary.
        window_size:
            Length of each window in **samples** (time points).
        overlap:
            Fractional overlap between consecutive windows in [0.0, 1.0).

    Returns:
        X_windows: np.ndarray, shape (batch, channels, time)
        y_windows: np.ndarray, shape (batch,)

        where:
          - `batch = n_trials * n_windows_per_trial`
          - Each window inherits the label of its parent trial.

    Notes:
        - Under the hood, this calls:
            loader.load_dataset(mode="timeseries")
          which expects the dataset config to use `format: raw`.
        - No feature extraction is performed here; the output remains raw
          time-series windows in (channels, time) format per sample.
    """
    # Delegate all dataset/config logic to DatasetLoader
    loader = DatasetLoader(config)
    X_raw, y_encoded, _ = loader.load_dataset(mode="timeseries")

    if X_raw.ndim != 3:
        raise ValueError(
            f"Expected raw EEG shape (n_trials, n_channels, n_times) in timeseries mode; "
            f"got {X_raw.shape}"
        )

    # Windowing: (n_trials, n_channels, n_times) → (n_trials, n_windows, n_channels, window_size)
    windows = sliding_window_segment_trials(
        trials=X_raw,
        window_size=window_size,
        overlap=overlap,
    )

    n_trials, n_windows, n_channels, n_samples = windows.shape
    if n_windows == 0:
        # No windows could be formed; return empty arrays with the correct rank
        return (
            np.zeros((0, X_raw.shape[1], window_size), dtype=X_raw.dtype),
            np.zeros((0,), dtype=y_encoded.dtype),
        )

    # Merge trial and window dimensions into a flat batch:
    #   (n_trials, n_windows, n_channels, window_size)
    # → (batch,    n_channels, window_size)
    X_windows = windows.reshape(n_trials * n_windows, n_channels, n_samples)

    # Repeat labels so each window inherits the label of its parent trial
    y_windows = np.repeat(y_encoded, n_windows)

    return X_windows, y_windows

