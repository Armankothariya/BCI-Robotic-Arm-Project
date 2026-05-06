import numpy as np
import time
import warnings
from functools import wraps
from scipy import signal
from sklearn.base import BaseEstimator, TransformerMixin
import mne
from mne.preprocessing import ICA

# Decorator for timeout
def timeout(seconds=60):
    def decorator(func):
        @wraps(func)
        def wrapper(*args, **kwargs):
            import signal
            import sys
            
            def _handle_timeout(signum, frame):
                raise TimeoutError("ICA fitting timed out")
                
            # Set the signal handler
            signal.signal(signal.SIGALRM, _handle_timeout)
            signal.alarm(seconds)  # Set timeout
            
            try:
                result = func(*args, **kwargs)
            finally:
                signal.alarm(0)  # Disable the alarm
                
            return result
        return wrapper
    return decorator

class EEGDenoiser(BaseEstimator, TransformerMixin):
    """
    A denoising pipeline for EEG data that includes:
    - Notch filtering for powerline noise removal
    - Optional Independent Component Analysis (ICA) for artifact removal
    
    Parameters:
        sfreq: float, sampling frequency in Hz
        notch_freq: float, frequency to notch filter (e.g., 50 or 60 Hz)
        ica_n_components: int or float, number of ICA components to keep
        use_ica: bool, whether to use ICA (can be disabled for faster processing)
        ica_timeout: int, maximum time in seconds to allow for ICA fitting
        random_state: int, random seed for reproducibility
    """
    def __init__(self, sfreq: float = 128.0, 
                 notch_freq: float = 50.0,
                 ica_n_components: float = 0.95,  # Can be float for variance explained
                 use_ica: bool = True,
                 ica_timeout: int = 60,
                 random_state: int = 42):
        self.sfreq = sfreq
        self.notch_freq = notch_freq
        self.ica_n_components = ica_n_components
        self.use_ica = use_ica
        self.ica_timeout = ica_timeout
        self.random_state = random_state
        self.ica_ = None
        self.ica_fitted_ = False
        
    @timeout()
    def _fit_ica(self, raw):
        """Internal method to fit ICA with timeout"""
        if not self.use_ica:
            return None
            
        print("Fitting ICA...")
        start_time = time.time()
        
        # Auto-detect number of components if not specified
        n_components = self.ica_n_components
        if isinstance(n_components, float):
            n_components = min(int(len(raw.ch_names) * 0.8), 15)  # Max 15 components
            print(f"Using {n_components} ICA components")
        
        # Initialize and fit ICA
        ica = ICA(
            n_components=n_components,
            max_iter='auto',
            random_state=self.random_state,
            method='infomax',  # More stable than 'fastica'
            fit_params=dict(extended=True)  # Better for EEG data
        )
        
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            ica.fit(raw, reject_by_annotation=True)
        
        print(f"ICA fitting completed in {time.time() - start_time:.1f} seconds")
        return ica
    
    def fit(self, X: np.ndarray, y=None):
        """Fit the denoiser on the data"""
        if len(X.shape) == 2:  # Single trial
            X = X[np.newaxis, ...]
        
        # Store shape for later
        self.n_channels_ = X.shape[1]
        self.n_samples_ = X.shape[2] if len(X.shape) > 2 else X.shape[1]
        
        # Convert to MNE format (n_epochs, n_channels, n_times)
        info = mne.create_info(
            ch_names=[f'ch_{i}' for i in range(X.shape[1])],
            sfreq=self.sfreq,
            ch_types='eeg'
        )
        
        # Use only a subset of the data for ICA fitting to save time
        max_samples = min(1000, X.shape[0])
        X_sample = X[:max_samples]
        
        # Concatenate all trials for ICA
        raw = mne.io.RawArray(
            np.concatenate(X_sample, axis=1),
            info
        )
        
        # Apply notch filter
        print("Applying notch filter...")
        raw.notch_filter(
            self.notch_freq, 
            fir_design='firwin',
            verbose=False
        )
        
        # Fit ICA if enabled
        if self.use_ica:
            try:
                self.ica_ = self._fit_ica(raw)
                self.ica_fitted_ = True
            except Exception as e:
                warnings.warn(f"ICA fitting failed: {str(e)}. Continuing without ICA.")
                self.ica_fitted_ = False
        
        return self
    
    def transform(self, X: np.ndarray) -> np.ndarray:
        """
        Apply denoising pipeline to the data
        
        Args:
            X: Input EEG data (n_epochs, n_channels, n_times) or (n_channels, n_times)
            
        Returns:
            Denoised EEG data with same shape as input
        """
        if not hasattr(self, 'n_channels_'):
            raise ValueError("Fit the denoiser first")
            
        input_shape = X.shape
        if len(input_shape) == 2:  # Single trial
            X = X[np.newaxis, ...]
        
        # Apply notch filter
        print("Applying notch filter to data...")
        X_filtered = np.array([self._apply_notch(x) for x in X])
        
        # Apply ICA if it was successfully fitted
        if self.use_ica and self.ica_fitted_ and self.ica_ is not None:
            print("Applying ICA...")
            try:
                # Create MNE Raw object
                info = mne.create_info(
                    [f'ch_{i}' for i in range(X_filtered.shape[1])],
                    self.sfreq,
                    ch_types='eeg'
                )
                
                # Process in chunks to save memory
                chunk_size = min(10, X_filtered.shape[0])
                cleaned_data = []
                
                for i in range(0, X_filtered.shape[0], chunk_size):
                    chunk = X_filtered[i:i+chunk_size]
                    
                    # Apply ICA
                    raw = mne.io.RawArray(
                        np.concatenate(chunk, axis=1),
                        info
                    )
                    
                    with warnings.catch_warnings():
                        warnings.simplefilter('ignore')
                        ica_sources = self.ica_.get_sources(raw).get_data()
                    
                    # Reshape back to (chunk_size, n_components, n_times)
                    n_components = ica_sources.shape[0]
                    n_times = chunk.shape[2]
                    chunk_cleaned = ica_sources.reshape(
                        n_components, -1, n_times
                    ).transpose(1, 0, 2)
                    
                    cleaned_data.append(chunk_cleaned)
                
                X_cleaned = np.concatenate(cleaned_data, axis=0)
                
            except Exception as e:
                warnings.warn(f"ICA transform failed: {str(e)}. Using notch-filtered data.")
                X_cleaned = X_filtered
        else:
            X_cleaned = X_filtered
        
        # Ensure output has same shape as input
        if len(input_shape) == 2:
            return X_cleaned.squeeze(0)
        return X_cleaned
    
    def _apply_notch(self, x: np.ndarray) -> np.ndarray:
        """
        Apply notch filter to remove power line noise
        
        Args:
            x: Input signal (n_channels, n_times)
            
        Returns:
            Filtered signal with same shape as input
        """
        if self.notch_freq is None or self.notch_freq == 0:
            return x
            
        # Design notch filter
        nyquist = 0.5 * self.sfreq
        freq = self.notch_freq / nyquist
        
        # Skip if notch frequency is above Nyquist
        if freq >= 1.0:
            warnings.warn(
                f"Notch frequency ({self.notch_freq} Hz) is at or above Nyquist "
                f"frequency ({nyquist} Hz). Skipping notch filter."
            )
            return x
            
        # Design and apply filter
        b, a = signal.iirnotch(
            w0=freq * nyquist,  # Center frequency
            Q=30,  # Quality factor
            fs=self.sfreq
        )
        
        # Apply filter along time axis (axis=1)
        return signal.filtfilt(b, a, x, axis=1)
