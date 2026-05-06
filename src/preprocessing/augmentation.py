import numpy as np
from scipy import ndimage
from typing import Optional
from sklearn.utils import check_random_state

class EEGAugmenter:
    """
    Data augmentation for EEG data to improve model generalization.
    Includes time warping, noise addition, and amplitude scaling.
    """
    def __init__(self, 
                 time_warp_sigma: float = 0.1,
                 noise_level: float = 0.01,
                 scaling_factor: float = 0.1,
                 random_state: Optional[int] = None):
        self.time_warp_sigma = time_warp_sigma
        self.noise_level = noise_level
        self.scaling_factor = scaling_factor
        self.random_state = random_state
        
    def augment(self, X: np.ndarray, y: np.ndarray, 
               target_class: int, n_augment: int = 5, return_indices: bool = False) -> tuple:
        """
        Augment samples of the target class
        
        Args:
            X: Input data (n_samples, n_channels, n_times)
            y: Labels (n_samples,)
            target_class: Class to augment
            n_augment: Number of augmented samples to generate per original sample
            
        Returns:
            Tuple of (augmented_X, augmented_y)
        """
        rng = check_random_state(self.random_state)
        target_idx = np.where(y == target_class)[0]
        
        if len(target_idx) == 0:
            return X, y
            
        augmented = []
        for idx in target_idx:
            for _ in range(n_augment):
                # Apply random combination of augmentations
                x_aug = X[idx].copy()
                
                if rng.rand() > 0.5:
                    x_aug = self._time_warp(x_aug, rng)
                if rng.rand() > 0.5:
                    x_aug = self._add_noise(x_aug, rng)
                if rng.rand() > 0.5:
                    x_aug = self._scale(x_aug, rng)
                    
                augmented.append(x_aug)
                
        if not augmented:
            return X, y
            
        augmented = np.stack(augmented)
        augmented_y = np.full(len(augmented), target_class)
        
        augmented_indices = np.tile(target_idx, n_augment)

        if return_indices:
            return (
                np.concatenate([X, augmented], axis=0),
                np.concatenate([y, augmented_y], axis=0),
                augmented_indices
            )
        else:
            return (
                np.concatenate([X, augmented], axis=0),
                np.concatenate([y, augmented_y], axis=0)
            )
    
    def _time_warp(self, x: np.ndarray, rng) -> np.ndarray:
        """Apply time warping using elastic deformation"""
        n_timesteps = x.shape[-1]
        warp = np.linspace(0, n_timesteps-1, n_timesteps)
        warp += rng.normal(0, self.time_warp_sigma, n_timesteps)
        warp = np.clip(warp, 0, n_timesteps-1)
        
        warped = np.zeros_like(x)
        for i in range(x.shape[0]):  # Apply to each channel
            warped[i] = np.interp(
                np.arange(n_timesteps), 
                warp, 
                x[i]
            )
        return warped
    
    def _add_noise(self, x: np.ndarray, rng) -> np.ndarray:
        """Add Gaussian noise with random scaling"""
        noise = rng.normal(
            0, 
            self.noise_level * np.std(x, axis=-1, keepdims=True), 
            x.shape
        )
        return x + noise
    
    def _scale(self, x: np.ndarray, rng) -> np.ndarray:
        """Random scaling of signal amplitude"""
        scale = 1 + rng.uniform(
            -self.scaling_factor, 
            self.scaling_factor, 
            (x.shape[0], 1)
        )
        return x * scale
