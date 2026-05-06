from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, Tuple

import numpy as np
from scipy import signal


TimeFreqMethod = Literal["stft"]


@dataclass(frozen=True)
class TimeFreqSpec:
    method: TimeFreqMethod = "stft"
    sampling_rate_hz: float = 128.0
    nperseg: int = 128
    noverlap: int = 96
    nfft: int = 256
    eps: float = 1e-10
    log_power: bool = True


def stft_spectrogram(
    x: np.ndarray,
    spec: TimeFreqSpec,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    STFT spectrogram per channel.

    Args:
        x: shape (n_channels, n_times)

    Returns:
        S: shape (n_channels, n_freqs, n_frames) [power or log-power]
        freqs: shape (n_freqs,)
        times: shape (n_frames,)
    """
    if x.ndim != 2:
        raise ValueError("x must be shape (n_channels, n_times)")

    specs = []
    freqs = None
    times = None
    for ch in range(x.shape[0]):
        f, t, Zxx = signal.stft(
            x[ch],
            fs=spec.sampling_rate_hz,
            nperseg=spec.nperseg,
            noverlap=spec.noverlap,
            nfft=spec.nfft,
            boundary=None,
            padded=False,
        )
        p = (np.abs(Zxx) ** 2).astype(np.float32)
        if spec.log_power:
            p = np.log10(p + spec.eps)
        specs.append(p)
        if freqs is None:
            freqs = f
            times = t
    S = np.stack(specs, axis=0)
    return S, freqs, times


def window_to_tf_tensor(
    window: np.ndarray,
    spec: TimeFreqSpec,
) -> np.ndarray:
    """
    Convert a single EEG window to a model-ready tensor.

    Input:
      window: shape (n_channels, n_times)

    Output:
      tensor: shape (n_freqs, n_frames, n_channels)  (channels-last, image-like)
    """
    S, _, _ = stft_spectrogram(window, spec)
    # (C, F, T) -> (F, T, C)
    return np.transpose(S, (1, 2, 0))

