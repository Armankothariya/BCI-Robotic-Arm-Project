"""
Data utilities for EEG emotion recognition pipeline.
Includes sample data generator for testing when real data is not available.
"""

import numpy as np
from typing import Tuple, Optional, List
from pathlib import Path


def generate_sample_eeg_data(
    n_subjects: int = 10,
    n_classes: int = 4,
    n_trials_per_class: int = 5,
    n_channels: int = 32,
    n_times: int = 1000,
    sampling_rate: float = 128.0,
    random_state: int = 42
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, List[str], List[str]]:
    """
    Generate synthetic EEG data for testing and demonstration.
    
    Args:
        n_subjects: Number of subjects/participants
        n_classes: Number of emotion classes
        n_trials_per_class: Number of trials per class per subject
        n_channels: Number of EEG channels
        n_times: Number of time points per trial
        sampling_rate: Sampling frequency in Hz
        random_state: Random seed for reproducibility
        
    Returns:
        X: EEG data (n_samples, n_channels, n_times)
        y: Class labels (n_samples,)
        groups: Subject IDs (n_samples,)
        ch_names: List of channel names
        class_names: List of class names
    """
    np.random.seed(random_state)
    
    # Calculate total samples
    n_samples = n_subjects * n_classes * n_trials_per_class
    
    # Initialize arrays
    X = np.zeros((n_samples, n_channels, n_times))
    y = np.zeros(n_samples, dtype=int)
    groups = np.zeros(n_samples, dtype=int)
    
    # Generate base frequency for each class (in Hz)
    # Different emotions have different dominant frequencies
    base_freqs = np.linspace(8, 20, n_classes)  # 8Hz to 20Hz
    
    # Generate time vector
    duration = n_times / sampling_rate  # Duration in seconds
    time_vec = np.linspace(0, duration, n_times)
    
    # Generate data for each subject, class, and trial
    sample_idx = 0
    for subj in range(n_subjects):
        # Add subject-specific variation
        subj_offset = np.random.normal(0, 0.2, n_channels)
        
        for class_idx in range(n_classes):
            # Class-specific frequency
            freq = base_freqs[class_idx] * (0.95 + 0.1 * np.random.rand())  # Add some variation
            
            for trial in range(n_trials_per_class):
                # Generate base signal for this trial
                base_signal = np.sin(2 * np.pi * freq * time_vec)
                
                # Add channel-specific patterns and noise
                for ch in range(n_channels):
                    # Channel-specific frequency modulation
                    ch_freq = 0.5 + 0.1 * ch
                    ch_phase = 2 * np.pi * np.random.rand()
                    ch_signal = np.sin(2 * np.pi * ch_freq * time_vec + ch_phase) * 0.5
                    
                    # Combine signals and add noise
                    signal = base_signal + ch_signal + subj_offset[ch]
                    noise = np.random.normal(0, 0.3, n_times)
                    
                    # Store in the data array
                    X[sample_idx, ch, :] = signal + noise
                
                # Set label and group
                y[sample_idx] = class_idx
                groups[sample_idx] = subj
                
                sample_idx += 1
    
    # Add channel names (standard 10-20 system)
    ch_names = [
        'Fp1', 'Fp2', 'F7', 'F3', 'Fz', 'F4', 'F8', 'T7', 'C3', 'Cz', 
        'C4', 'T8', 'P7', 'P3', 'Pz', 'P4', 'P8', 'O1', 'O2', 'Fpz',
        'FC1', 'FC2', 'CP1', 'CP2', 'FC5', 'FC6', 'CP5', 'CP6', 'TP9', 'TP10',
        'POz', 'Oz'
    ]
    
    # Ensure we have enough channel names
    if len(ch_names) < n_channels:
        ch_names.extend([f'Ch{i+1}' for i in range(len(ch_names), n_channels)])
    else:
        ch_names = ch_names[:n_channels]
    
    # Class names
    class_names = ['Neutral', 'Happy', 'Sad', 'Angry'][:n_classes]
    
    return X, y, groups, ch_names, class_names


def load_real_data(data_path: str, config: dict) -> Optional[Tuple[np.ndarray, np.ndarray, np.ndarray, List[str], List[str]]]:
    """
    Attempt to load real EEG data from file.
    
    Args:
        data_path: Path to data file
        config: Configuration dictionary
        
    Returns:
        Tuple of (X, y, groups, ch_names, class_names) if successful, None otherwise
    """
    data_path = Path(data_path)
    
    if not data_path.exists():
        return None
    
    try:
        # Try loading from various formats
        if data_path.suffix == '.csv':
            import pandas as pd
            df = pd.read_csv(data_path)
            
            # Assume last column is label
            label_col = config.get('label_column', 'label')
            if label_col not in df.columns:
                label_col = df.columns[-1]
            
            # Extract features and labels
            feature_cols = [col for col in df.columns if col != label_col]
            X = df[feature_cols].values
            
            # Convert to 3D if needed (assume tabular format)
            # For tabular data, we'll need to reshape or use as features
            if len(X.shape) == 2:
                # This is tabular data, not raw EEG
                # Return None to trigger sample data generation
                return None
            
            y = df[label_col].values
            
            # Encode labels if needed
            from sklearn.preprocessing import LabelEncoder
            le = LabelEncoder()
            y = le.fit_transform(y)
            
            # Generate dummy groups if not available
            groups = np.arange(len(y)) // (len(y) // 10)  # 10 subjects
            
            # Dummy channel names
            ch_names = [f'Ch{i+1}' for i in range(X.shape[1])]
            class_names = le.classes_.tolist()
            
            return X, y, groups, ch_names, class_names
            
    except Exception as e:
        print(f"Error loading real data: {e}")
        return None
    
    return None

