import os
import sys
import numpy as np
import pandas as pd
import joblib
import yaml
import json
from datetime import datetime
from pathlib import Path

# Add src to path
sys.path.append(str(Path(__file__).parent))

import tensorflow as tf

# Configure TensorFlow for single-threaded execution to avoid multiprocessing issues on Windows
print("Configuring TensorFlow for single-threaded execution...")
tf.config.threading.set_inter_op_parallelism_threads(1)
tf.config.threading.set_intra_op_parallelism_threads(1)

# Import custom modules
from src.pipeline.emotion_pipeline import EmotionRecognitionPipeline
from src.utils.visualization import (
    plot_confusion_matrix,
    plot_training_history,
    plot_feature_importance,
    plot_eeg_timeseries,
    plot_spectrogram
)
from src.utils.cross_validation import LOSOCVEvaluator

# Set random seed for reproducibility
RANDOM_STATE = 42
np.random.seed(RANDOM_STATE)

def load_sample_data(test_mode: bool = True):
    """
    Load sample EEG data for demonstration with consistent shapes.
    
    Args:
        test_mode: If True, use a smaller dataset for faster testing
        
    Returns:
        X: EEG data (n_samples, n_channels, n_times)
        y: Class labels (n_samples,)
        groups: Subject IDs (n_samples,)
        ch_names: List of channel names
        class_names: List of class names
    """
    print(f"Generating {'test' if test_mode else 'full'} sample EEG data...")
    
    # Define dataset parameters
    if test_mode:
        # Smaller dataset for testing
        n_subjects = 3           # Reduced from 10
        n_classes = 2            # Reduced from 4
        n_trials_per_class = 2   # Reduced from 5
        n_channels = 16          # Reduced from 32
        n_times = 500            # Reduced from 1000
    else:
        # Full dataset parameters
        n_subjects = 10
        n_classes = 4
        n_trials_per_class = 5
        n_channels = 32
        n_times = 1000
    
    # Calculate total samples
    n_samples = n_subjects * n_classes * n_trials_per_class
    
    # Initialize arrays
    X = np.zeros((n_samples, n_channels, n_times))
    y = np.zeros(n_samples, dtype=int)
    groups = np.zeros(n_samples, dtype=int)
    
    # Generate base frequency for each class (in Hz)
    base_freqs = np.linspace(8, 20, n_classes)  # 8Hz to 20Hz
    
    # Generate time vector
    time_vec = np.linspace(0, 4, n_times)  # 4 seconds of data
    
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
                    signal = base_signal + ch_signal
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
    
    # Class names
    class_names = ['Neutral', 'Happy', 'Sad', 'Angry'][:n_classes]
    
    # Print dataset info
    print(f"Generated {n_samples} samples across {n_subjects} subjects")
    print(f"Class distribution: {dict(zip(class_names, np.bincount(y)))}")
    print(f"Samples per subject: {dict(zip(range(n_subjects), np.bincount(groups)[:n_subjects]))}")
    
    return X, y, groups, ch_names, class_names

def run_analysis():
    """Run the complete analysis pipeline"""
    print("--- Starting Analysis ---")
    
    # Configuration
    test_mode = True  # Set to False for full dataset
    
    # Create results directory structure
    results_dir = Path("results")
    figures_dir = results_dir / "figures"
    models_dir = results_dir / "models"
    reports_dir = results_dir / "reports"
    
    # Create directories if they don't exist
    for d in [results_dir, figures_dir, models_dir, reports_dir]:
        d.mkdir(parents=True, exist_ok=True)
    
    for dir_path in [results_dir, figures_dir, models_dir, reports_dir]:
        dir_path.mkdir(parents=True, exist_ok=True)
    
    # Load data
    print("Loading data...")
    X, y, groups, ch_names, class_names = load_sample_data(test_mode=test_mode)
    
    print(f"Loaded data: {X.shape[0]} samples, {X.shape[1]} channels, {X.shape[2]} time points")
    
    # Print data shapes for debugging
    print(f"X shape: {X.shape}")
    print(f"y shape: {y.shape}")
    print(f"groups shape: {groups.shape}")
    print(f"Class distribution: {dict(zip(*np.unique(y, return_counts=True)))}")
    
    # Initialize pipeline
    print("Initializing pipeline...")
    # EmotionRecognitionPipeline only takes config_path parameter
    # It will load config from default location or you can specify a path
    pipeline = EmotionRecognitionPipeline()
    
    # Save config for reference
    with open(reports_dir / "config_used.yaml", 'w') as f:
        yaml.dump(pipeline.config, f)
    
    # Example: Plot sample EEG time series
    print("Generating sample EEG plots...")
    sample_idx = 0
    try:
        plot_eeg_timeseries(
            X[sample_idx],
            ch_names=ch_names,
            title=f'Sample EEG - {class_names[y[sample_idx]]}',
            save_path=figures_dir / 'sample_eeg.png'
        )
    except Exception as e:
        print(f"Warning: Could not generate EEG plot: {e}")
    
    # Train model
    print("Training model...")
    try:
        results = pipeline.train(X, y, groups, model_type='eegnet')
        
        # Save model
        pipeline.save(models_dir / "emotion_pipeline")
        
        # Generate predictions for evaluation
        print("Generating predictions...")
        y_pred = pipeline.predict(X)
        
        # Plot confusion matrix
        print("Generating evaluation plots...")
        try:
            plot_confusion_matrix(
                y, y_pred,
                class_names=class_names,
                title='Confusion Matrix',
                save_path=figures_dir / 'confusion_matrix.png'
            )
        except Exception as e:
            print(f"Warning: Could not generate confusion matrix: {e}")
        
        # If using Keras, plot training history
        if hasattr(pipeline, 'model') and hasattr(pipeline.model, 'history_'):
            try:
                plot_training_history(
                    pipeline.model.history_,
                    metrics=['loss', 'accuracy'],
                    save_path=figures_dir / 'training_history.png'
                )
            except Exception as e:
                print(f"Warning: Could not plot training history: {e}")
        
        # Generate sample spectrogram
        try:
            plot_spectrogram(
                X[0],
                ch_names=ch_names[:1],
                title=f'Spectrogram - {class_names[y[0]]}',
                save_path=figures_dir / 'sample_spectrogram.png'
            )
        except Exception as e:
            print(f"Warning: Could not generate spectrogram: {e}")
        
        # Save results summary
        # Convert numpy types to native Python types for JSON serialization
        class_dist = dict(zip(*np.unique(y, return_counts=True)))
        class_dist = {int(k): int(v) for k, v in class_dist.items()}
        
        results_summary = {
            'timestamp': datetime.now().isoformat(),
            'model_type': 'EEGNet',
            'num_samples': int(len(X)),
            'num_channels': int(X.shape[1]),
            'num_classes': int(len(np.unique(y))),
            'class_distribution': class_dist,
            'evaluation_metrics': results
        }
        
        with open(reports_dir / 'results_summary.json', 'w') as f:
            json.dump(results_summary, f, indent=2)
        
        # Print summary
        print("\n" + "="*50)
        print("ANALYSIS COMPLETE")
        print("="*50)
        print(f"Results saved to: {results_dir.absolute()}")
        print("\nSummary:")
        print(f"- Model: {results_summary['model_type']}")
        print(f"- Samples: {results_summary['num_samples']}")
        print(f"- Channels: {results_summary['num_channels']}")
        print(f"- Classes: {results_summary['num_classes']}")
        print("\nClass distribution:")
        for cls, count in results_summary['class_distribution'].items():
            print(f"  {class_names[cls]}: {count} samples")
        
        print("\nEvaluation metrics:")
        for metric, scores in results_summary['evaluation_metrics'].items():
            if 'mean' in scores:
                print(f"- {metric}: {scores['mean']:.4f} ± {scores.get('std', 0):.4f}")
            else:
                print(f"- {metric}: {scores}")
        
        return results_summary
        
    except Exception as e:
        print(f"Error during model training: {e}")
        print("Falling back to a simpler model...")
        
        # Try with a simpler model (Random Forest)
        try:
            print("Trying with Random Forest model...")
            results = pipeline.train(X, y, groups, model_type='rf')
            
            # Save model
            pipeline.save(models_dir / "emotion_pipeline_rf")
            
            # Generate predictions for evaluation
            print("Generating predictions...")
            y_pred = pipeline.predict(X)
            
            # Plot confusion matrix
            print("Generating evaluation plots...")
            try:
                plot_confusion_matrix(
                    y, y_pred,
                    class_names=class_names,
                    title='Confusion Matrix (Random Forest)',
                    save_path=figures_dir / 'confusion_matrix_rf.png'
                )
            except Exception as e:
                print(f"Warning: Could not generate confusion matrix: {e}")
            
        # Save results summary
        # Convert numpy types to native Python types for JSON serialization
        class_dist = dict(zip(*np.unique(y, return_counts=True)))
        class_dist = {int(k): int(v) for k, v in class_dist.items()}
        
        results_summary = {
            'timestamp': datetime.now().isoformat(),
            'model_type': 'RandomForest',
            'num_samples': int(len(X)),
            'num_channels': int(X.shape[1]),
            'num_classes': int(len(np.unique(y))),
            'class_distribution': class_dist,
            'evaluation_metrics': results
        }
            
            with open(reports_dir / 'results_summary_rf.json', 'w') as f:
                json.dump(results_summary, f, indent=2)
            
            # Print summary
            print("\n" + "="*50)
            print("ANALYSIS COMPLETE (with Random Forest)")
            print("="*50)
            print(f"Results saved to: {results_dir.absolute()}")
            print("\nSummary:")
            print(f"- Model: {results_summary['model_type']}")
            print(f"- Samples: {results_summary['num_samples']}")
            print(f"- Channels: {results_summary['num_channels']}")
            print(f"- Classes: {results_summary['num_classes']}")
            print("\nClass distribution:")
            for cls, count in results_summary['class_distribution'].items():
                print(f"  {class_names[cls]}: {count} samples")
            
            print("\nEvaluation metrics:")
            for metric, scores in results_summary['evaluation_metrics'].items():
                if 'mean' in scores:
                    print(f"- {metric}: {scores['mean']:.4f} ± {scores.get('std', 0):.4f}")
                else:
                    print(f"- {metric}: {scores}")
            
            return results_summary
            
        except Exception as e2:
            print(f"Error with Random Forest model: {e2}")
            print("Analysis failed. Please check the error messages above.")
            return None

if __name__ == "__main__":
    run_analysis()
