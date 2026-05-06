import numpy as np
from scipy import signal
from typing import Dict, List, Optional, Union
from sklearn.base import BaseEstimator, TransformerMixin

class SpectralFeatureExtractor(BaseEstimator, TransformerMixin):
    """
    Extract spectral features from EEG data including:
    - Band power in delta, theta, alpha, beta, gamma bands
    - Relative and absolute power spectral density
    - Spectral edge frequencies
    """
    def __init__(self, 
                 sfreq: float = 128.0,
                 bands: Optional[Dict[str, tuple]] = None,
                 relative: bool = True,
                 n_fft: int = 256,
                 normalize: bool = True):
        """
        Initialize the spectral feature extractor
        
        Args:
            sfreq: Sampling frequency in Hz
            bands: Dictionary of frequency bands with names as keys and (fmin, fmax) tuples as values
            relative: Whether to compute relative band powers
            n_fft: FFT window size
            normalize: Whether to normalize features
        """
        self.sfreq = sfreq
        self.n_fft = n_fft
        self.relative = relative
        self.normalize = normalize
        
        if bands is None:
            self.bands = {
                'delta': (0.5, 4),
                'theta': (4, 8),
                'alpha': (8, 13),
                'beta': (13, 30),
                'gamma': (30, 45)
            }
        else:
            self.bands = bands
            
    def fit(self, X: np.ndarray, y=None):
        """Fit the transformer (no-op, exists for scikit-learn compatibility)"""
        return self
        
    def transform(self, X: np.ndarray) -> np.ndarray:
        """
        Extract spectral features from EEG data
        
        Args:
            X: Input data of shape (n_samples, n_channels, n_times)
            
        Returns:
            Feature matrix of shape (n_samples, n_features)
        """
        if len(X.shape) == 2:  # Single sample
            X = X[np.newaxis, ...]
            
        features = []
        for x in X:
            sample_feats = []
            for ch in x:  # Process each channel
                # Compute PSD using Welch's method
                f, psd = signal.welch(
                    ch, 
                    fs=self.sfreq, 
                    nperseg=min(self.n_fft, len(ch)),
                    noverlap=self.n_fft // 2
                )
                
                # Compute band powers
                band_powers = self._compute_band_powers(f, psd)
                sample_feats.extend(band_powers)
                
                # Add spectral edge frequencies
                sef = self._compute_spectral_edge_frequencies(f, psd)
                sample_feats.extend(sef)
                
                # Add spectral entropy
                sample_feats.append(self._spectral_entropy(psd))
                
            features.append(sample_feats)
            
        features = np.array(features)
        
        # Normalize if requested
        if self.normalize:
            features = (features - np.mean(features, axis=0)) / (np.std(features, axis=0) + 1e-10)
            
        return features
    
    def _compute_band_powers(self, f: np.ndarray, psd: np.ndarray) -> List[float]:
        """Compute power in each frequency band"""
        band_powers = []
        total_power = np.trapz(psd, f) if self.relative else 1.0
        
        for band_name, (fmin, fmax) in self.bands.items():
            mask = (f >= fmin) & (f <= fmax)
            if not np.any(mask):
                band_powers.extend([0.0] * 2)  # Power and mean freq
                continue
                
            # Compute band power
            power = np.trapz(psd[mask], f[mask])
            if self.relative:
                power /= total_power
                
            # Compute mean frequency in band
            mean_freq = np.sum(f[mask] * psd[mask]) / (np.sum(psd[mask]) + 1e-10)
            
            band_powers.extend([power, mean_freq])
            
        return band_powers
    
    def _compute_spectral_edge_frequencies(self, f: np.ndarray, psd: np.ndarray, 
                                         percentiles: List[float] = [50, 90, 95]) -> List[float]:
        """Compute spectral edge frequencies at given percentiles"""
        total_power = np.trapz(psd, f)
        sef = []
        
        for p in percentiles:
            cum_power = np.cumsum(psd)
            cum_power = cum_power / cum_power[-1] * 100  # Normalize to percentage
            idx = np.searchsorted(cum_power, p)
            sef.append(f[min(idx, len(f)-1)])
            
        return sef
    
    def _spectral_entropy(self, psd: np.ndarray) -> float:
        """Compute spectral entropy"""
        psd_norm = psd / (np.sum(psd) + 1e-10)
        return -np.sum(psd_norm * np.log2(psd_norm + 1e-10))
