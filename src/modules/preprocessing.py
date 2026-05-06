# modules/preprocessing.py

import numpy as np
from scipy.signal import butter, lfilter

def butter_bandpass(lowcut, highcut, fs, order=5):
    """
    Create a Butterworth bandpass filter.

    Args:
        lowcut (float): Low frequency cutoff in Hz.
        highcut (float): High frequency cutoff in Hz.
        fs (float): Sampling frequency in Hz.
        order (int): Filter order.

    Returns:
        b, a (tuple): Filter coefficients.
    """
    nyq = 0.5 * fs  # Nyquist frequency (half the sampling rate)
    low = lowcut / nyq  # Normalized low cutoff
    high = highcut / nyq  # Normalized high cutoff
    b, a = butter(order, [low, high], btype='band')  # Get filter coefficients
    return b, a

def bandpass_filter(data, lowcut, highcut, fs, order=5):
    """
    Apply a bandpass filter to EEG data.

    Args:
        data (np.ndarray): EEG data of shape (samples, channels).
        lowcut (float): Low frequency cutoff in Hz.
        highcut (float): High frequency cutoff in Hz.
        fs (float): Sampling rate in Hz.
        order (int): Filter order.

    Returns:
        filtered_data (np.ndarray): Filtered EEG data, same shape as input.
    """
    b, a = butter_bandpass(lowcut, highcut, fs, order=order)  # Get filter coefficients
    filtered_data = lfilter(b, a, data, axis=0)  # Apply filter to all channels
    return filtered_data

def preprocess(data, config):
    """
    Apply preprocessing steps to EEG data based on config.

    Args:
        data (np.ndarray): EEG data of shape (samples x channels).
        config (dict): Dictionary containing preprocessing parameters.

    Returns:
        data (np.ndarray): Preprocessed EEG data.
    """
    # If bandpass filter config is provided, apply it
    if 'bandpass' in config:
        bp = config['bandpass']
        data = bandpass_filter(
            data,
            lowcut=bp['lowcut'],
            highcut=bp['highcut'],
            fs=bp['fs'],
            order=bp.get('order', 5)  # Default order = 5
        )

    # Future preprocessing options to be added:
    # - Notch filter to remove powerline noise
    # - Z-score normalization
    # - Baseline correction
    # - Artifact rejection (e.g., eye blink, muscle noise)

    return data


# ============================================================
# Sliding window segmentation for time-series EEG (Phase-2)
# ============================================================

def _compute_window_step(window_size: int, overlap: float) -> int:
    """
    Compute step size in samples from window size and overlap fraction.

    Args:
        window_size: Window length in samples (must be > 0).
        overlap: Fraction of overlap between consecutive windows in [0, 1).

    Returns:
        step: Hop size in samples (>= 1).
    """
    if window_size <= 0:
        raise ValueError("window_size must be > 0")
    if not (0.0 <= overlap < 1.0):
        raise ValueError("overlap must be in [0, 1)")
    step = int(round(window_size * (1.0 - overlap)))
    return max(step, 1)


def sliding_window_segment(
    data: np.ndarray,
    window_size: int,
    overlap: float = 0.5,
) -> np.ndarray:
    """
    Segment a single continuous EEG recording into overlapping windows.

    This is a low-level utility that operates on:
      - (n_times,)            → returns (n_windows, window_size)
      - (n_channels, n_times) → returns (n_windows, n_channels, window_size)

    Args:
        data: 1D or 2D array with time along the last axis.
        window_size: Window length in samples.
        overlap: Fractional overlap between consecutive windows (0.0–<1.0).

    Returns:
        windows: Segmented data.
    """
    if data.ndim == 1:
        data_2d = data[None, :]
    elif data.ndim == 2:
        data_2d = data
    else:
        raise ValueError("data must be 1D (n_times,) or 2D (n_channels, n_times)")

    n_channels, n_times = data_2d.shape
    if window_size > n_times:
        raise ValueError(
            f"window_size ({window_size}) cannot be larger than n_times ({n_times})"
        )

    step = _compute_window_step(window_size, overlap)
    starts = np.arange(0, n_times - window_size + 1, step, dtype=int)
    if starts.size == 0:
        return np.zeros((0, n_channels, window_size), dtype=data_2d.dtype)

    # Gather windows: (n_channels, n_windows, window_size) → (n_windows, n_channels, window_size)
    idx = starts[:, None] + np.arange(window_size, dtype=int)[None, :]
    windows = np.take(data_2d, idx, axis=1).transpose(1, 0, 2)

    # If original data was 1D, squeeze channel dimension.
    if data.ndim == 1:
        return windows[:, 0, :]
    return windows


def sliding_window_segment_trials(
    trials: np.ndarray,
    window_size: int,
    overlap: float = 0.5,
) -> np.ndarray:
    """
    Segment multiple trials into windows.

    Expected input:
      - trials shape: (n_trials, n_channels, n_times)

    Output:
      - windows shape: (n_trials, n_windows_per_trial, n_channels, window_size)
        (n_windows_per_trial may vary logically; here we keep the same for all
         trials assuming equal length).
    """
    if trials.ndim != 3:
        raise ValueError("trials must have shape (n_trials, n_channels, n_times)")

    n_trials, n_channels, n_times = trials.shape
    if window_size > n_times:
        raise ValueError(
            f"window_size ({window_size}) cannot be larger than n_times ({n_times})"
        )

    step = _compute_window_step(window_size, overlap)
    starts = np.arange(0, n_times - window_size + 1, step, dtype=int)
    if starts.size == 0:
        return np.zeros((n_trials, 0, n_channels, window_size), dtype=trials.dtype)

    n_windows = starts.size
    all_windows = np.empty(
        (n_trials, n_windows, n_channels, window_size), dtype=trials.dtype
    )

    for i in range(n_trials):
        trial = trials[i]  # (n_channels, n_times)
        idx = starts[:, None] + np.arange(window_size, dtype=int)[None, :]
        w = np.take(trial, idx, axis=1)  # (n_windows, n_channels, window_size)
        all_windows[i] = w

    return all_windows