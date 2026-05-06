import numpy as np
import os
import matplotlib
# Handle headless environments (e.g., servers, Docker)
try:
    # Set non-interactive backend if DISPLAY is not available
    if os.environ.get('DISPLAY') is None and os.name != 'nt':
        matplotlib.use('Agg')
    import matplotlib.pyplot as plt
except ImportError:
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

import seaborn as sns
from typing import Dict, List, Optional, Tuple, Union
from pathlib import Path

# Set style (handle different matplotlib versions)
try:
    plt.style.use('seaborn-v0_8-darkgrid')
except OSError:
    try:
        plt.style.use('seaborn-darkgrid')
    except OSError:
        plt.style.use('default')
sns.set_palette("husl")

def plot_confusion_matrix(y_true: np.ndarray, 
                        y_pred: np.ndarray, 
                        class_names: List[str] = None,
                        title: str = 'Confusion Matrix',
                        save_path: Optional[str] = None,
                        figsize: Tuple[int, int] = (10, 8),
                        cmap: str = 'Blues',
                        show_values: bool = True,
                        normalize: bool = True) -> plt.Figure:
    """
    Plot a confusion matrix with optional normalization.
    
    Args:
        y_true: True labels
        y_pred: Predicted labels
        class_names: List of class names
        title: Plot title
        save_path: Path to save the figure (optional)
        figsize: Figure size (width, height)
        cmap: Colormap for the heatmap
        show_values: Whether to show values in the cells
        normalize: Whether to normalize the confusion matrix
        
    Returns:
        Matplotlib figure
    """
    from sklearn.metrics import confusion_matrix
    
    # Compute confusion matrix
    cm = confusion_matrix(y_true, y_pred)
    
    # Normalize if requested
    if normalize:
        cm = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]
        fmt = '.2f'
    else:
        fmt = 'd'
    
    # Create figure
    fig, ax = plt.subplots(figsize=figsize)
    
    # Plot heatmap
    sns.heatmap(
        cm, 
        annot=show_values, 
        fmt=fmt,
        cmap=cmap,
        square=True,
        cbar=True,
        ax=ax,
        linewidths=0.5,
        linecolor='lightgray',
        annot_kws={'size': 10}
    )
    
    # Set labels and title
    if class_names is None:
        class_names = [f'Class {i}' for i in range(len(cm))]
    
    ax.set_xlabel('Predicted label', fontsize=12)
    ax.set_ylabel('True label', fontsize=12)
    ax.set_title(title, fontsize=14, pad=20)
    
    # Set tick labels
    ax.set_xticks(np.arange(len(class_names)) + 0.5)
    ax.set_yticks(np.arange(len(class_names)) + 0.5)
    ax.set_xticklabels(class_names, rotation=45, ha='right', fontsize=10)
    ax.set_yticklabels(class_names, rotation=0, fontsize=10)
    
    # Adjust layout
    plt.tight_layout()
    
    # Save figure if path is provided
    if save_path is not None:
        save_path = Path(save_path)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    
    return fig

def plot_training_history(history: Dict[str, List[float]], 
                         metrics: List[str] = ['loss', 'accuracy'],
                         figsize: Tuple[int, int] = (12, 5),
                         save_path: Optional[str] = None) -> plt.Figure:
    """
    Plot training and validation metrics over epochs.
    
    Args:
        history: Training history from Keras model.fit()
        metrics: List of metrics to plot
        figsize: Figure size (width, height)
        save_path: Path to save the figure (optional)
        
    Returns:
        Matplotlib figure
    """
    fig, axes = plt.subplots(1, len(metrics), figsize=figsize)
    
    if len(metrics) == 1:
        axes = [axes]
    
    for i, metric in enumerate(metrics):
        ax = axes[i]
        
        # Plot training metric
        if f'train_{metric}' in history:
            train_metric = history[f'train_{metric}']
            epochs = range(1, len(train_metric) + 1)
            ax.plot(epochs, train_metric, 'b-', label=f'Training {metric}')
        
        # Plot validation metric if available
        if f'val_{metric}' in history:
            val_metric = history[f'val_{metric}']
            epochs = range(1, len(val_metric) + 1)
            ax.plot(epochs, val_metric, 'r-', label=f'Validation {metric}')
        
        ax.set_title(f'Training and Validation {metric.capitalize()}')
        ax.set_xlabel('Epochs')
        ax.set_ylabel(metric.capitalize())
        ax.legend()
        ax.grid(True, linestyle='--', alpha=0.7)
    
    plt.tight_layout()
    
    # Save figure if path is provided
    if save_path is not None:
        save_path = Path(save_path)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    
    return fig

def plot_feature_importance(feature_importances: np.ndarray,
                          feature_names: List[str] = None,
                          top_n: int = 20,
                          figsize: Tuple[int, int] = (12, 8),
                          title: str = 'Feature Importance',
                          save_path: Optional[str] = None) -> plt.Figure:
    """
    Plot feature importance scores.
    
    Args:
        feature_importances: Array of feature importance scores
        feature_names: List of feature names
        top_n: Number of top features to plot
        figsize: Figure size (width, height)
        title: Plot title
        save_path: Path to save the figure (optional)
        
    Returns:
        Matplotlib figure
    """
    # Sort features by importance
    indices = np.argsort(feature_importances)[-top_n:][::-1]
    
    # Create figure
    fig, ax = plt.subplots(figsize=figsize)
    
    # Plot horizontal bar chart
    if feature_names is None:
        feature_names = [f'Feature {i}' for i in range(len(feature_importances))]
    
    y_pos = np.arange(len(indices))
    ax.barh(y_pos, feature_importances[indices], align='center', color='skyblue')
    ax.set_yticks(y_pos)
    ax.set_yticklabels([feature_names[i] for i in indices])
    ax.invert_yaxis()
    ax.set_xlabel('Importance Score')
    ax.set_title(title)
    
    # Add value labels
    for i, v in enumerate(feature_importances[indices]):
        ax.text(v + 0.01, i, f'{v:.3f}', color='black', va='center')
    
    plt.tight_layout()
    
    # Save figure if path is provided
    if save_path is not None:
        save_path = Path(save_path)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    
    return fig

def plot_eeg_timeseries(data: np.ndarray,
                       sfreq: float = 128.0,
                       ch_names: List[str] = None,
                       start_time: float = 0.0,
                       duration: float = None,
                       figsize: Tuple[int, int] = (15, 10),
                       title: str = 'EEG Time Series',
                       save_path: Optional[str] = None) -> plt.Figure:
    """
    Plot EEG time series data.
    
    Args:
        data: EEG data (n_channels, n_times)
        sfreq: Sampling frequency in Hz
        ch_names: List of channel names
        start_time: Start time in seconds
        duration: Duration to plot in seconds (if None, plot all)
        figsize: Figure size (width, height)
        title: Plot title
        save_path: Path to save the figure (optional)
        
    Returns:
        Matplotlib figure
    """
    n_channels, n_times = data.shape
    
    # Calculate time vector
    times = np.arange(n_times) / sfreq + start_time
    
    # Limit duration if specified
    if duration is not None:
        end_sample = int((start_time + duration) * sfreq)
        if end_sample > n_times:
            end_sample = n_times
        data = data[:, :end_sample]
        times = times[:end_sample]
    
    # Create figure
    fig, axes = plt.subplots(n_channels, 1, figsize=figsize, sharex=True)
    
    if n_channels == 1:
        axes = [axes]
    
    # Plot each channel
    for i in range(n_channels):
        ax = axes[i]
        ax.plot(times, data[i], 'k-', linewidth=0.8)
        
        # Add channel name
        if ch_names is not None and i < len(ch_names):
            ax.set_ylabel(ch_names[i], rotation=0, ha='right', va='center')
        else:
            ax.set_ylabel(f'Ch {i+1}', rotation=0, ha='right', va='center')
        
        # Remove top and right spines
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
        ax.spines['bottom'].set_visible(False)
        
        # Add grid
        ax.grid(True, linestyle='--', alpha=0.3, axis='x')
        
        # Remove y-ticks
        ax.set_yticks([])
    
    # Set x-label for the last subplot
    axes[-1].set_xlabel('Time (s)')
    
    # Set title
    fig.suptitle(title, y=1.02)
    
    plt.tight_layout()
    
    # Save figure if path is provided
    if save_path is not None:
        save_path = Path(save_path)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    
    return fig

def plot_spectrogram(data: np.ndarray,
                    sfreq: float = 128.0,
                    ch_names: List[str] = None,
                    fmin: float = 1.0,
                    fmax: float = 45.0,
                    n_fft: int = 256,
                    cmap: str = 'viridis',
                    figsize: Tuple[int, int] = (15, 10),
                    title: str = 'Spectrogram',
                    save_path: Optional[str] = None) -> plt.Figure:
    """
    Plot spectrogram for EEG data.
    
    Args:
        data: EEG data (n_channels, n_times)
        sfreq: Sampling frequency in Hz
        ch_names: List of channel names
        fmin: Minimum frequency to display
        fmax: Maximum frequency to display
        n_fft: FFT window size
        cmap: Colormap for the spectrogram
        figsize: Figure size (width, height)
        title: Plot title
        save_path: Path to save the figure (optional)
        
    Returns:
        Matplotlib figure
    """
    from scipy import signal
    import matplotlib.dates as mdates
    
    n_channels = data.shape[0]
    
    # Create figure
    fig, axes = plt.subplots(n_channels, 1, figsize=figsize, sharex=True)
    
    if n_channels == 1:
        axes = [axes]
    
    # Plot spectrogram for each channel
    for i in range(n_channels):
        ax = axes[i]
        
        # Compute spectrogram
        f, t, Sxx = signal.spectrogram(
            data[i],
            fs=sfreq,
            nperseg=n_fft,
            noverlap=n_fft // 2,
            scaling='density'
        )
        
        # Plot
        im = ax.pcolormesh(t, f, 10 * np.log10(Sxx), cmap=cmap, shading='auto')
        
        # Set y-axis limits
        ax.set_ylim(fmin, fmax)
        
        # Add colorbar
        cbar = plt.colorbar(im, ax=ax, pad=0.1)
        cbar.set_label('Power/Frequency (dB/Hz)')
        
        # Add channel name
        if ch_names is not None and i < len(ch_names):
            ax.set_ylabel(f'{ch_names[i]}\nFrequency (Hz)', rotation=0, ha='right', va='center')
        else:
            ax.set_ylabel(f'Ch {i+1}\nFrequency (Hz)', rotation=0, ha='right', va='center')
        
        # Remove top and right spines
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
    
    # Set x-label for the last subplot
    axes[-1].set_xlabel('Time (s)')
    
    # Set title
    fig.suptitle(title, y=1.02)
    
    plt.tight_layout()
    
    # Save figure if path is provided
    if save_path is not None:
        save_path = Path(save_path)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    
    return fig

def plot_3d_feature_space(features: np.ndarray,
                         labels: np.ndarray,
                         class_names: List[str] = None,
                         figsize: Tuple[int, int] = (10, 8),
                         title: str = '3D Feature Space',
                         save_path: Optional[str] = None) -> plt.Figure:
    """
    Plot features in 3D space.
    
    Args:
        features: Feature matrix (n_samples, 3)
        labels: Class labels (n_samples,)
        class_names: List of class names
        figsize: Figure size (width, height)
        title: Plot title
        save_path: Path to save the figure (optional)
        
    Returns:
        Matplotlib figure
    """
    from mpl_toolkits.mplot3d import Axes3D
    
    if features.shape[1] < 3:
        raise ValueError("At least 3 features are required for 3D visualization.")
    
    # Get unique classes
    unique_labels = np.unique(labels)
    
    # Create figure
    fig = plt.figure(figsize=figsize)
    ax = fig.add_subplot(111, projection='3d')
    
    # Plot each class
    for i, label in enumerate(unique_labels):
        mask = (labels == label)
        label_name = f'Class {label}' if class_names is None or len(class_names) <= i else class_names[i]
        ax.scatter(
            features[mask, 0], 
            features[mask, 1], 
            features[mask, 2],
            label=label_name,
            alpha=0.7,
            s=50
        )
    
    # Set labels and title
    ax.set_xlabel('Feature 1')
    ax.set_ylabel('Feature 2')
    ax.set_zlabel('Feature 3')
    ax.set_title(title)
    
    # Add legend
    ax.legend()
    
    # Adjust view
    ax.view_init(elev=20, azim=45)
    
    plt.tight_layout()
    
    # Save figure if path is provided
    if save_path is not None:
        save_path = Path(save_path)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    
    return fig
