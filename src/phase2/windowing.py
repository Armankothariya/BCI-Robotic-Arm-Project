from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple

import numpy as np


@dataclass(frozen=True)
class WindowSpec:
    """Defines how raw EEG is chopped into overlapping windows."""

    window_seconds: float
    step_seconds: float
    sampling_rate_hz: float

    def window_size(self) -> int:
        return max(1, int(round(self.window_seconds * self.sampling_rate_hz)))

    def step_size(self) -> int:
        return max(1, int(round(self.step_seconds * self.sampling_rate_hz)))


def sliding_window_view_1d(x: np.ndarray, window: int, step: int) -> np.ndarray:
    """
    Create overlapping windows over the last axis.

    Args:
        x: shape (..., n_times)
        window: window length in samples
        step: hop length in samples

    Returns:
        windows: shape (..., n_windows, window)
    """
    if x.ndim < 1:
        raise ValueError("x must have at least 1 dimension")
    n = x.shape[-1]
    if window > n:
        raise ValueError(f"window ({window}) cannot be larger than n_times ({n})")
    if step <= 0:
        raise ValueError("step must be > 0")

    starts = np.arange(0, n - window + 1, step, dtype=int)
    # Build index matrix for vectorized gathering
    idx = starts[:, None] + np.arange(window, dtype=int)[None, :]
    return np.take(x, idx, axis=-1)


def window_raw_eeg(
    eeg: np.ndarray,
    spec: WindowSpec,
    *,
    drop_last_incomplete: bool = True,
    pad_mode: str = "constant",
    pad_value: float = 0.0,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Window raw EEG into fixed-length segments.

    Expected input:
      - eeg shape: (n_channels, n_times) OR (n_times,)

    Returns:
      - windows shape: (n_windows, n_channels, window_size)
      - window_start_samples shape: (n_windows,)
    """
    if eeg.ndim == 1:
        eeg = eeg[None, :]
    if eeg.ndim != 2:
        raise ValueError("eeg must be 1D (n_times,) or 2D (n_channels, n_times)")

    n_channels, n_times = eeg.shape
    w = spec.window_size()
    step = spec.step_size()

    if n_times < w:
        if drop_last_incomplete:
            return np.zeros((0, n_channels, w), dtype=eeg.dtype), np.zeros((0,), dtype=int)
        # pad to at least one window
        pad = w - n_times
        eeg = np.pad(eeg, ((0, 0), (0, pad)), mode=pad_mode, constant_values=pad_value)
        n_times = eeg.shape[1]

    remainder = (n_times - w) % step
    if remainder != 0 and not drop_last_incomplete:
        pad = step - remainder
        eeg = np.pad(eeg, ((0, 0), (0, pad)), mode=pad_mode, constant_values=pad_value)
        n_times = eeg.shape[1]

    starts = np.arange(0, n_times - w + 1, step, dtype=int)
    # Gather windows for each channel
    # Result: (n_channels, n_windows, w) -> transpose to (n_windows, n_channels, w)
    windows = sliding_window_view_1d(eeg, w, step).transpose(1, 0, 2)
    return windows, starts


def pick_center_window(windows: np.ndarray) -> Optional[np.ndarray]:
    """Utility for quick demos: pick the center window if any exist."""
    if windows.shape[0] == 0:
        return None
    return windows[windows.shape[0] // 2]

