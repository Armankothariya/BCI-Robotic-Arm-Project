"""
tf_representation.py
=====================

STFT-based time-frequency representation for EEG windows.

Input:
    windows: (batch, channels, time)
Output:
    tf_repr: (batch, channels, frequency, time)

This module is intentionally independent of any model/training code and can be
used by both Phase-1 and Phase-2 pipelines wherever a time-frequency tensor is
needed.
"""

from __future__ import annotations

from typing import Tuple

import numpy as np
from scipy import signal


def stft_time_frequency(
    windows: np.ndarray,
    fs: float,
    *,
    nperseg: int = 128,
    noverlap: int = 96,
    nfft: int = 256,
    log_power: bool = True,
    eps: float = 1e-10,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Compute STFT-based time-frequency representation for a batch of EEG windows.

    Args:
        windows:
            Array of shape (batch, channels, time).
        fs:
            Sampling frequency in Hz.
        nperseg:
            Length of each STFT segment (in samples).
        noverlap:
            Number of points to overlap between segments.
        nfft:
            Number of FFT points.
        log_power:
            If True, return log10 power; otherwise return linear power.
        eps:
            Small constant added before log10 to avoid log(0).

    Returns:
        tf_repr:
            Array of shape (batch, channels, n_freqs, n_frames).
        freqs:
            Array of frequency bins, shape (n_freqs,).
        times:
            Array of STFT frame times, shape (n_frames,).
    """
    if windows.ndim != 3:
        raise ValueError(
            f"`windows` must have shape (batch, channels, time); got {windows.shape}"
        )

    batch, n_channels, n_times = windows.shape
    if nperseg > n_times:
        raise ValueError(
            f"nperseg ({nperseg}) cannot be larger than window time dimension ({n_times})"
        )

    tf_list = []
    freqs = None
    times = None

    for b in range(batch):
        batch_specs = []
        for ch in range(n_channels):
            f, t, Zxx = signal.stft(
                windows[b, ch],
                fs=fs,
                nperseg=nperseg,
                noverlap=noverlap,
                nfft=nfft,
                boundary=None,
                padded=False,
            )
            p = (np.abs(Zxx) ** 2).astype(np.float32)
            if log_power:
                p = np.log10(p + eps)
            batch_specs.append(p)  # (n_freqs, n_frames)

            if freqs is None:
                freqs = f
                times = t

        # (channels, n_freqs, n_frames)
        tf_batch = np.stack(batch_specs, axis=0)
        tf_list.append(tf_batch)

    # (batch, channels, n_freqs, n_frames)
    tf_repr = np.stack(tf_list, axis=0)
    return tf_repr, freqs, times

