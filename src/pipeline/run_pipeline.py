# =========================
# UNIFIED EEG EMOTION CLASSIFICATION PIPELINE
# Supports: Traditional ML (RF, XGBoost, SVM) + Deep Learning (EEGNet)
# Handles: Tabular data + Raw EEG time-series
# Evaluation: Standard CV + Subject-wise (LOSOCV)
# =========================

import os
import sys
import time
import json
import logging
from datetime import datetime
from pathlib import Path

# Add the project root to the Python path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..')))

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.StreamHandler(),
        logging.FileHandler('logs/pipeline.log')
    ]
)
logger = logging.getLogger(__name__)

# Use relative imports for modules within the same package
from ..modules.config_loader import load_config
from ..modules.data_loader import DatasetLoader
from ..modules.preprocessing import bandpass_filter
from ..modules.research_evaluator import ResearchEvaluator
from ..modules.hyperparameter_logger import HyperparameterLogger

# Phase-2 real-time / automation modules (kept additive to avoid breaking Phase-1)
from ..modules.timeseries_loader import load_windowed_eeg
from ..modules.tf_representation import stft_time_frequency
from ..modules.inference_engine import InferenceConfig, StreamingInferenceEngine
from ..modules.emotion_to_action import EmotionToActionMapper
from ..modules.iot_client import IoTClientConfig, IoTClient
from ..modules.automation_controller import AutomationController
from ..runtime.runtime_state import (
    append_log as rt_append_log,
    append_transition as rt_append_transition,
    apply_phase2_frame,
    get_state as rt_get_state,
    reset_phase2_session_counters,
    set_running,
    update_emotion as rt_update_emotion,
)

# Import EmotionRecognitionPipeline
try:
    from src.pipeline.emotion_pipeline import EmotionRecognitionPipeline
    PIPELINE_CLASS_AVAILABLE = True
except ImportError as e:
    logger.warning(f"EmotionRecognitionPipeline not available: {e}")
    PIPELINE_CLASS_AVAILABLE = False

# Import visualization utilities
try:
    from src.utils.visualization import (
        plot_confusion_matrix,
        plot_training_history,
        plot_eeg_timeseries,
        plot_spectrogram,
        plot_feature_importance
    )
    VISUALIZATION_AVAILABLE = True
except ImportError as e:
    logger.warning(f"Visualization utilities not available: {e}")
    VISUALIZATION_AVAILABLE = False

# Import data utilities for sample data generation
try:
    from src.utils.data_utils import generate_sample_eeg_data, load_real_data
    DATA_UTILS_AVAILABLE = True
except ImportError as e:
    logger.warning(f"Data utilities not available: {e}")
    DATA_UTILS_AVAILABLE = False

# Deep learning imports (optional)
try:
    import tensorflow as tf
    from src.preprocessing.denoising import EEGDenoiser
    from src.preprocessing.augmentation import EEGAugmenter
    from src.features.spectral import SpectralFeatureExtractor
    from src.models.eegnet import EEGNet
    from src.utils.cross_validation import LOSOCVEvaluator
    DEEP_LEARNING_AVAILABLE = True
except ImportError as e:
    DEEP_LEARNING_AVAILABLE = False
    logger.warning(f"Deep learning modules not available: {e}")
    logger.info("Only traditional ML models will be available")

# Traditional ML imports
from sklearn.model_selection import train_test_split, GridSearchCV, GroupKFold, cross_validate
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.pipeline import Pipeline
from sklearn.svm import SVC
from sklearn.metrics import classification_report, confusion_matrix, f1_score, accuracy_score
from sklearn.ensemble import RandomForestClassifier
from sklearn.dummy import DummyClassifier
from xgboost import XGBClassifier
from sklearn.utils import resample

import numpy as np
import joblib
import pandas as pd
import yaml
from typing import Dict, Any, Tuple, Optional, Union, List

# =========================
# CONSOLIDATED RESULTS OUTPUT
# =========================


def _losocv_model_role(key: str) -> str:
    if key == "random_forest_losocv":
        return "Primary — LOSOCV candidate (same spec as exported RF)"
    if "label_shuffled" in key.lower() or "labelshuffled" in key.lower():
        return "Sanity check — shuffled labels (expect ~chance)"
    if "dummy" in key.lower():
        return "Baseline — majority-class DummyClassifier"
    return "Other"


def _format_pm(mean: Optional[float], std: Optional[float]) -> str:
    if mean is None:
        return "—"
    if std is not None and not (isinstance(std, float) and np.isnan(std)):
        return f"{mean:.4f} +/- {std:.4f}"
    return f"{mean:.4f}"


def print_models_evaluation_summary(
    all_results: Dict[str, Any],
    *,
    evaluation_mode: str,
    footer_lines: Optional[List[str]] = None,
) -> None:
    """
    Print all models, primary metrics (accuracy / F1), and role to stdout.
    Supports LOSOCV summaries (mean_*, overall_*) and train/test metrics dicts.
    """
    if not all_results:
        print("\n[Results summary] No model results to display.\n")
        return

    print("\n" + "=" * 80)
    print(f"MODEL RESULTS SUMMARY ({evaluation_mode})")
    print("=" * 80)

    if evaluation_mode.upper().startswith("LOSOCV"):
        header = (
            f"{'Model key':<36} {'Role':<42} {'Mean acc':<18} {'Mean F1':<18} "
            f"{'Overall acc':<12} {'Overall F1':<12}"
        )
        print(header)
        print("-" * 80)
        for key in sorted(all_results.keys()):
            r = all_results[key]
            if not isinstance(r, dict):
                print(f"{key:<36} {'(non-dict result)':<42}")
                continue
            role = _losocv_model_role(key)
            m_acc = r.get("mean_accuracy")
            s_acc = r.get("std_accuracy")
            m_f1 = r.get("mean_f1")
            s_f1 = r.get("std_f1")
            o_acc = r.get("overall_accuracy")
            o_f1 = r.get("overall_f1")
            print(
                f"{key:<36} {role:<42} "
                f"{_format_pm(m_acc, s_acc):<18} {_format_pm(m_f1, s_f1):<18} "
                f"{(f'{o_acc:.4f}' if o_acc is not None else '—'):<12} "
                f"{(f'{o_f1:.4f}' if o_f1 is not None else '—'):<12}"
            )
    else:
        header = (
            f"{'Model key':<20} {'Accuracy':<12} {'F1 macro':<12} "
            f"{'F1 weighted':<12} {'Eval method':<22}"
        )
        print(header)
        print("-" * 80)
        for key in sorted(all_results.keys()):
            r = all_results[key]
            if not isinstance(r, dict):
                print(f"{key:<20} {'(non-dict result)':<50}")
                continue
            acc = r.get("accuracy") or r.get("val_accuracy")
            f1m = r.get("f1_macro")
            f1w = r.get("f1_weighted")
            ev = r.get("evaluation_method", "—")
            acc_s = f"{float(acc):.4f}" if acc is not None else "—"
            f1m_s = f"{float(f1m):.4f}" if f1m is not None else "—"
            f1w_s = f"{float(f1w):.4f}" if f1w is not None else "—"
            print(f"{key:<20} {acc_s:<12} {f1m_s:<12} {f1w_s:<12} {str(ev):<22}")

    print("=" * 80)
    if footer_lines:
        for line in footer_lines:
            print(line)
        print("=" * 80)
    print()


def print_saved_metrics_summary_from_disk() -> bool:
    """
    If a prior run wrote metrics_summary_losocv.json or metrics_summary.json,
    print the same style of table (from disk). Returns True if a file was printed.
    """
    reports = Path("results/reports")
    candidates = [
        reports / "metrics_summary_losocv.json",
        reports / "metrics_summary.json",
    ]
    for path in candidates:
        if not path.is_file():
            continue
        try:
            raw = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        inner = raw.get("results")
        if not isinstance(inner, dict):
            continue
        mode = "LOSOCV" if "losocv" in path.name else "train/test"
        extra: List[str] = []
        extra.append(f"(Loaded from {path})")
        ev = raw.get("evaluation_method")
        if isinstance(ev, str):
            extra.append(f"Recorded evaluation: {ev}")
        di = raw.get("data_info")
        if isinstance(di, dict) and di:
            extra.append(
                f"Data snapshot: source={di.get('source')} | format={di.get('format')} "
                f"| n_samples={di.get('n_samples')} | classes={di.get('n_classes')}"
            )
        print_models_evaluation_summary(inner, evaluation_mode=f"{mode} [saved]", footer_lines=extra)
        return True
    print(
        "\n[Results summary] No results/reports/metrics_summary_losocv.json or "
        "metrics_summary.json found. Run with pipeline_type: phase1 and LOSOCV "
        "to generate a full metrics file.\n"
    )
    return False


# =========================
# SETUP OUTPUT DIRECTORIES
# =========================

def setup_output_directories():
    """Create all required output directories"""
    dirs = [
        "results",
        "results/models",
        "results/figures",
        "results/reports",
        "logs"
    ]
    for dir_path in dirs:
        Path(dir_path).mkdir(parents=True, exist_ok=True)
    logger.info(f"Created output directories: {dirs}")

# =========================
# DATA LOADING WITH FALLBACK
# =========================

def load_data_with_fallback(config: dict) -> Tuple[np.ndarray, np.ndarray, np.ndarray, list, list, dict]:
    """
    Load data with fallback to sample data generator.
    
    Returns:
        X, y, groups, ch_names, class_names, metadata
    """
    dataset_key = config.get('use_dataset', 'kaggle_temp')
    dataset_config = config.get('datasets', {}).get(dataset_key, {})
    data_format = dataset_config.get('format', 'tabular')
    
    logger.info(f"Attempting to load dataset: {dataset_key} (format: {data_format})")
    
    # Try loading real data
    try:
        loader = DatasetLoader()
        loader.config = config
        eeg_data, labels_encoded, label_encoder = loader.load_dataset()
        class_names = label_encoder.classes_.tolist()
        
        # Extract subject IDs if available
        groups = None
        if hasattr(loader, 'subject_ids') and loader.subject_ids is not None:
            groups = loader.subject_ids
        else:
            # Generate dummy groups
            groups = np.arange(len(labels_encoded)) // (len(labels_encoded) // 10)
        
        # Handle data format
        if data_format == 'raw':
            # Ensure 3D shape: (n_samples, n_channels, n_times)
            if len(eeg_data.shape) == 2:
                eeg_data = eeg_data.reshape(eeg_data.shape[0], 1, eeg_data.shape[1])
            
            ch_names = [f'Ch{i+1}' for i in range(eeg_data.shape[1])]
            metadata = {
                'source': 'real_data',
                'format': 'raw',
                'sampling_rate': dataset_config.get('sampling_rate', 128),
                'n_channels': eeg_data.shape[1],
                'n_times': eeg_data.shape[2]
            }
            return eeg_data, labels_encoded, groups, ch_names, class_names, metadata
        else:
            # Tabular data - return as features
            ch_names = [f'Feature_{i}' for i in range(eeg_data.shape[1])]
            metadata = {
                'source': 'real_data',
                'format': 'tabular',
                'n_features': eeg_data.shape[1]
            }
            return eeg_data, labels_encoded, groups, ch_names, class_names, metadata
            
    except Exception as e:
        logger.warning(f"Failed to load real data: {e}")
        logger.info("Falling back to sample data generator...")
        
        # Generate sample data
        if DATA_UTILS_AVAILABLE:
            X, y, groups, ch_names, class_names = generate_sample_eeg_data(
                n_subjects=10,
                n_classes=4,
                n_trials_per_class=5,
                n_channels=32,
                n_times=1000,
                sampling_rate=128.0,
                random_state=42
            )
            metadata = {
                'source': 'synthetic',
                'format': 'raw',
                'sampling_rate': 128.0,
                'n_channels': X.shape[1],
                'n_times': X.shape[2]
            }
            return X, y, groups, ch_names, class_names, metadata
        else:
            raise RuntimeError("Cannot load data and data utilities not available")

# =========================
# ADVANCED PREPROCESSING FOR RAW EEG
# =========================

def preprocess_raw_eeg(X, y=None, groups=None, config=None):
    """
    Advanced preprocessing for raw EEG data (denoising, augmentation).
    Only used when format='raw' and advanced_preprocessing=True in config.
    """
    if not DEEP_LEARNING_AVAILABLE:
        logger.warning("Deep learning modules not available. Skipping advanced preprocessing.")
        return X if y is None else (X, y) if groups is None else (X, y, groups)
    
    # Initialize denoiser
    denoising_config = config.get('denoising', {}) if config else {}
    denoiser = EEGDenoiser(**denoising_config)
    X_clean = denoiser.fit_transform(X)
    
    # Data augmentation if labels provided
    if y is not None:
        augment_config = config.get('augmentation', {}) if config else {}
        target_class = augment_config.pop('target_class', 1)
        augmenter = EEGAugmenter(**augment_config)
        
        X_aug, y_aug, aug_indices = augmenter.augment(
            X_clean, y, target_class=target_class, return_indices=True
        )
        
        if groups is not None:
            groups_aug = np.concatenate([groups, groups[aug_indices]])
            return X_aug, y_aug, groups_aug
        return X_aug, y_aug
    
    return X_clean

# =========================
# MODEL TRAINING FUNCTIONS
# =========================

class EEGFeatureExtractor(BaseEstimator, TransformerMixin):
    """scikit-learn compatible wrapper around research-grade EEG feature extraction.

    This transformer ensures that feature extraction is executed *inside* each
    cross-validation fold, so that no information from a held-out subject
    influences the features of the training subjects.
    """

    def __init__(self,
                 fs: int = 128,
                 include_bandpower: bool = True,
                 include_stft: bool = False,
                 include_entropy: bool = False,
                 include_wavelet: bool = False,
                 normalize: bool = True):
        self.fs = fs
        self.include_bandpower = include_bandpower
        self.include_stft = include_stft
        self.include_entropy = include_entropy
        self.include_wavelet = include_wavelet
        self.normalize = normalize

    def fit(self, X, y=None):
        # No dataset-level parameters are learned here; all operations are
        # per-sample and will be applied separately in each CV fold.
        return self

    def transform(self, X):
        from ..modules.feature_extraction import extract_features

        # X is expected to be raw EEG with shape (n_samples, n_channels, n_times).
        features = extract_features(
            eeg_data=X,
            dataset_format='raw',
            fs=self.fs,
            include_bandpower=self.include_bandpower,
            include_stft=self.include_stft,
            include_entropy=self.include_entropy,
            include_wavelet=self.include_wavelet,
            normalize=self.normalize,
        )
        return features


def train_evaluate_model(model, param_grid, X_train, y_train, X_test, y_test, model_name, evaluator, hp_logger, class_names, groups_train=None, groups_test=None, use_losocv=False):
    """Train and evaluate a model with hyperparameter tuning and comprehensive evaluation."""
    logger.info(f"\n{'='*80}\nTRAINING {model_name.upper()} MODEL\n{'='*80}")
    
    # Use LOSOCV if groups are available and requested
    if use_losocv and groups_train is not None:
        logger.info(f"[INFO] Using Leave-One-Subject-Out Cross-Validation (LOSOCV) for {model_name}")
        from sklearn.model_selection import LeaveOneGroupOut
        
        # Combine train and test for LOSOCV
        X_all = np.concatenate([X_train, X_test], axis=0)
        y_all = np.concatenate([y_train, y_test], axis=0)
        groups_all = np.concatenate([groups_train, groups_test], axis=0) if groups_test is not None else groups_train
        
        # Use LOSOCV for hyperparameter tuning
        cv = LeaveOneGroupOut()
        logger.info(f"  Number of subjects: {len(np.unique(groups_all))}")
        logger.info(f"  Number of CV folds: {cv.get_n_splits(X_all, y_all, groups_all)}")
        
        grid = GridSearchCV(
            model,
            param_grid,
            cv=cv,
            n_jobs=-1,
            scoring='accuracy',
            verbose=1
        )
        
        grid.fit(X_all, y_all, groups=groups_all)
    else:
        # Standard cross-validation
        if groups_train is not None:
            logger.info(f"[INFO] Using GroupKFold cross-validation for {model_name}")
            from sklearn.model_selection import GroupKFold
            cv = GroupKFold(n_splits=min(5, len(np.unique(groups_train))))
            grid = GridSearchCV(
                model,
                param_grid,
                cv=cv,
                n_jobs=-1,
                scoring='accuracy',
                verbose=1
            )
            grid.fit(X_train, y_train, groups=groups_train)
        else:
            # Standard K-fold CV
            grid = GridSearchCV(
                model,
                param_grid,
                cv=5,
                n_jobs=-1,
                scoring='accuracy',
                verbose=1
            )
            grid.fit(X_train, y_train)
    logger.info(f"Best {model_name} parameters: {grid.best_params_}")
    
    # Log hyperparameters
    hp_df, hp_summary = hp_logger.log_grid_search(
        model_name,
        param_grid,
        grid.cv_results_,
        grid.best_params_,
        grid.best_score_
    )
    
    # For LOSOCV, we evaluate using LOSOCV results, not a separate test set
    if use_losocv and groups_train is not None:
        logger.info(f"\n{'='*80}")
        logger.info(f"LOSOCV EVALUATION - {model_name}")
        logger.info(f"{'='*80}")
        logger.info(f"LOSOCV Mean Score: {grid.best_score_:.4f} ({grid.best_score_*100:.2f}%)")
        logger.info(f"Best Parameters: {grid.best_params_}")
        
        # Train final model on all data with best parameters
        final_model = grid.best_estimator_
        final_model.fit(X_all, y_all)
        
        # For visualization, use predictions from the best model
        # We'll use cross-validation predictions if available, otherwise predict on all data
        from sklearn.model_selection import cross_val_predict, LeaveOneGroupOut
        cv = LeaveOneGroupOut()
        y_pred = cross_val_predict(final_model, X_all, y_all, groups=groups_all, cv=cv, n_jobs=-1)
        y_proba = None  # For LOSOCV, probability predictions are more complex
        
        # Calculate LOSOCV accuracy
        losocv_accuracy = accuracy_score(y_all, y_pred)
        logger.info(f"LOSOCV Accuracy: {losocv_accuracy:.4f} ({losocv_accuracy*100:.2f}%)")
        logger.info(f"{'='*80}\n")
        
        # Use all data for evaluation metrics
        y_test_for_metrics = y_all
    else:
        # Predictions on TEST SET
        y_pred = grid.predict(X_test)
        y_proba = grid.predict_proba(X_test) if hasattr(grid, 'predict_proba') else None
        
        # Calculate test set accuracy
        test_accuracy = accuracy_score(y_test, y_pred)
        
        logger.info(f"\n{'='*80}")
        logger.info(f"TEST SET EVALUATION - {model_name}")
        logger.info(f"{'='*80}")
        logger.info(f"CV Best Score (on training): {grid.best_score_:.4f} ({grid.best_score_*100:.2f}%)")
        logger.info(f"TEST SET Accuracy: {test_accuracy:.4f} ({test_accuracy*100:.2f}%)")
        logger.info(f"{'='*80}\n")
        
        y_test_for_metrics = y_test
        final_model = grid.best_estimator_
    
    # Comprehensive evaluation
    metrics = evaluator.comprehensive_metrics(
        y_test_for_metrics, y_pred, y_proba, class_names
    )
    
    # Print key metrics
    logger.info(f"Key Metrics on Test Set:")
    logger.info(f"  Accuracy: {metrics['accuracy']:.4f} ({metrics['accuracy']*100:.2f}%)")
    logger.info(f"  F1-Score (Macro): {metrics['f1_macro']:.4f}")
    logger.info(f"  F1-Score (Weighted): {metrics['f1_weighted']:.4f}")
    logger.info(f"  Precision (Macro): {metrics['precision_macro']:.4f}")
    logger.info(f"  Recall (Macro): {metrics['recall_macro']:.4f}")
    logger.info(f"  Cohen's Kappa: {metrics['cohen_kappa']:.4f}")
    logger.info(f"  Matthews Correlation: {metrics['matthews_corrcoef']:.4f}\n")
    
    # ROC curves for models that support probability estimates
    if y_proba is not None:
        try:
            roc_results = evaluator.plot_roc_curves(
                y_test_for_metrics, y_proba, class_names, model_name
            )
            metrics['roc'] = roc_results
        except Exception as e:
            logger.warning(f"Could not generate ROC curves: {e}")
    
    # Latency measurement
    try:
        # Use appropriate data for latency measurement
        if use_losocv and groups_train is not None:
            latency_X = X_all[:min(100, len(X_all))]  # Sample for latency test
        else:
            latency_X = X_test
        latency_results = evaluator.measure_latency(
            final_model, latency_X, n_iterations=1000
        )
        metrics['latency'] = latency_results
    except Exception as e:
        logger.warning(f"Could not measure latency: {e}")
    
    # Per-class analysis
    per_class = evaluator.per_class_analysis(
        y_test_for_metrics, y_pred, class_names
    )
    metrics['per_class'] = per_class
    
    # Save the trained model
    model_path = f"results/models/{model_name.lower()}_model.joblib"
    joblib.dump(final_model, model_path)
    logger.info(f"\nSaved {model_name} model to {model_path}")
    
    # Add LOSOCV info to metrics if used
    if use_losocv and groups_train is not None:
        metrics['evaluation_method'] = 'LOSOCV'
        metrics['n_subjects'] = len(np.unique(groups_all))
        metrics['n_folds'] = cv.get_n_splits(X_all, y_all, groups_all)
    else:
        metrics['evaluation_method'] = 'train_test_split'
    
    return final_model, metrics

def train_eegnet_model(X_train, y_train, X_test, y_test, groups_train=None, groups_test=None, 
                      config=None, evaluator=None, class_names=None):
    """Train and evaluate EEGNet (deep learning) model."""
    if not DEEP_LEARNING_AVAILABLE:
        raise ImportError("Deep learning modules not available. Install TensorFlow to use EEGNet.")
    
    logger.info(f"\n{'='*80}\nTRAINING EEGNET MODEL\n{'='*80}")
    
    # Get model configuration
    model_config = config.get('model', {}) if config else {}
    training_config = config.get('training', {}) if config else {}
    
    n_classes = len(np.unique(y_train))
    n_channels = X_train.shape[1] if len(X_train.shape) == 3 else 1
    n_times = X_train.shape[2] if len(X_train.shape) == 3 else X_train.shape[1]
    
    # Reshape for CNN (add channel dimension if needed)
    if len(X_train.shape) == 3:
        X_train_reshaped = X_train[..., np.newaxis]  # (n_samples, n_channels, n_times, 1)
        X_test_reshaped = X_test[..., np.newaxis]
    else:
        # If 2D, assume (n_samples, n_times) and add channel dimension
        X_train_reshaped = X_train.reshape(X_train.shape[0], 1, X_train.shape[1], 1)
        X_test_reshaped = X_test.reshape(X_test.shape[0], 1, X_test.shape[1], 1)
        n_channels = 1
    
    # Initialize EEGNet
    model = EEGNet(
        n_classes=n_classes,
        n_channels=n_channels,
        n_samples=n_times,
        **model_config
    )
    
    # Compile model
    learning_rate = training_config.get('learning_rate', 0.001)
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=learning_rate),
        loss='sparse_categorical_crossentropy',
        metrics=['accuracy']
    )
    
    # Callbacks
    callbacks = []
    if training_config.get('early_stopping', True):
        callbacks.append(tf.keras.callbacks.EarlyStopping(
            patience=training_config.get('patience', 10),
            restore_best_weights=True,
            monitor='val_loss'
        ))
    
    # Subject-wise evaluation if groups provided
    training_history = None
    if groups_train is not None:
        logger.info("[INFO] Performing subject-wise evaluation (LOSOCV)...")
        losocv_evaluator = LOSOCVEvaluator(
            model,
            metrics={
                'accuracy': lambda y_true, y_pred: np.mean(y_true == y_pred),
                'f1': lambda y_true, y_pred: f1_score(y_true, y_pred, average='macro')
            },
            random_state=config.get('random_state', 42) if config else 42
        )
        
        # Combine train and test for LOSOCV
        X_all = np.concatenate([X_train_reshaped, X_test_reshaped], axis=0)
        y_all = np.concatenate([y_train, y_test], axis=0)
        groups_all = np.concatenate([groups_train, groups_test], axis=0) if groups_test is not None else groups_train
        
        results = losocv_evaluator.evaluate(
            X_all, y_all, groups_all,
            batch_size=training_config.get('batch_size', 32),
            epochs=training_config.get('epochs', 100),
            callbacks=callbacks,
            verbose=1
        )
        
        model = losocv_evaluator.get_best_model()
    else:
        # Standard train-test evaluation
        logger.info("[INFO] Performing standard train-test evaluation...")
        history = model.fit(
            X_train_reshaped, y_train,
            validation_data=(X_test_reshaped, y_test),
            batch_size=training_config.get('batch_size', 32),
            epochs=training_config.get('epochs', 100),
            callbacks=callbacks,
            verbose=1
        )
        training_history = history.history
        
        # Evaluate
        y_pred_proba = model.predict(X_test_reshaped)
        y_pred = np.argmax(y_pred_proba, axis=1)
        
        # Calculate metrics
        if evaluator:
            metrics = evaluator.comprehensive_metrics(
                y_test, y_pred, y_pred_proba, class_names
            )
        else:
            metrics = {
                'accuracy': np.mean(y_test == y_pred),
                'f1_macro': f1_score(y_test, y_pred, average='macro')
            }
        
        results = metrics
        results['training_history'] = training_history
    
    # Save model
    model_path = "results/models/eegnet_model"
    model.save(model_path)
    logger.info(f"\nSaved EEGNet model to {model_path}")
    
    return model, results

# =========================
# VISUALIZATION FUNCTIONS
# =========================

def generate_all_plots(X, y, y_pred, class_names, ch_names, training_history=None, 
                       model_name="Model", metadata=None):
    """Generate all required plots: confusion matrix, EEG sample, spectrogram, training history."""
    logger.info("Generating visualization plots...")
    
    if not VISUALIZATION_AVAILABLE:
        logger.warning("Visualization utilities not available. Skipping plots.")
        return
    
    figures_dir = Path("results/figures")
    figures_dir.mkdir(parents=True, exist_ok=True)
    
    # 1. Confusion Matrix
    try:
        logger.info("  - Generating confusion matrix...")
        plot_confusion_matrix(
            y, y_pred,
            class_names=class_names,
            title=f'Confusion Matrix - {model_name}',
            save_path=figures_dir / f'{model_name.lower()}_confusion_matrix.png'
        )
        logger.info(f"    ✓ Saved to {figures_dir / f'{model_name.lower()}_confusion_matrix.png'}")
    except Exception as e:
        logger.warning(f"    ✗ Could not generate confusion matrix: {e}")
    
    # 2. Sample EEG Time Series
    try:
        logger.info("  - Generating sample EEG plot...")
        if len(X.shape) == 3:  # Raw EEG data
            sample_idx = 0
            plot_eeg_timeseries(
                X[sample_idx],
                sfreq=metadata.get('sampling_rate', 128.0) if metadata else 128.0,
                ch_names=ch_names[:min(len(ch_names), X.shape[1])],
                title=f'Sample EEG - {class_names[y[sample_idx]]}',
                save_path=figures_dir / 'sample_eeg.png'
            )
            logger.info(f"    ✓ Saved to {figures_dir / 'sample_eeg.png'}")
        else:
            logger.info("    ⚠ Skipping EEG plot (tabular data)")
    except Exception as e:
        logger.warning(f"    ✗ Could not generate EEG plot: {e}")
    
    # 3. Spectrogram
    try:
        logger.info("  - Generating spectrogram...")
        if len(X.shape) == 3:  # Raw EEG data
            sample_idx = 0
            plot_spectrogram(
                X[sample_idx],
                sfreq=metadata.get('sampling_rate', 128.0) if metadata else 128.0,
                ch_names=ch_names[:min(len(ch_names), X.shape[1])],
                title=f'Spectrogram - {class_names[y[sample_idx]]}',
                save_path=figures_dir / 'sample_spectrogram.png'
            )
            logger.info(f"    ✓ Saved to {figures_dir / 'sample_spectrogram.png'}")
        else:
            logger.info("    ⚠ Skipping spectrogram (tabular data)")
    except Exception as e:
        logger.warning(f"    ✗ Could not generate spectrogram: {e}")
    
    # 4. Training History (if available)
    if training_history is not None:
        try:
            logger.info("  - Generating training history plot...")
            plot_training_history(
                training_history,
                metrics=['loss', 'accuracy'],
                save_path=figures_dir / f'{model_name.lower()}_training_history.png'
            )
            logger.info(f"    ✓ Saved to {figures_dir / f'{model_name.lower()}_training_history.png'}")
        except Exception as e:
            logger.warning(f"    ✗ Could not generate training history: {e}")
    else:
        logger.info("    ⚠ No training history available (skipping)")


def run_phase2_realtime_pipeline(config: dict,
                                 automation: Optional[AutomationController] = None) -> None:
    """
    Phase-2 execution path:
      timeseries_loader -> tf_representation -> deep learning model
      -> emotion_to_action -> iot_client

    This function is intentionally self-contained and does not modify
    or interfere with the Phase-1 (classical) flow.
    """
    logger.info("=" * 80)
    logger.info("Starting Phase-2 DEEP LEARNING + AUTOMATION pipeline")
    logger.info("=" * 80)

    phase2_cfg = config.get("phase2", {})
    if not phase2_cfg.get("enabled", False):
        logger.error(
            "Phase-2 is disabled in config.yaml (phase2.enabled: false). "
            "Enable it and configure model/iot settings to use this pipeline."
        )
        return

    dataset_key = config.get("use_dataset", "deap")
    dataset_cfg = config.get("datasets", {}).get(dataset_key, {})
    if dataset_cfg.get("format") != "raw":
        logger.error(
            f"Phase-2 requires a RAW EEG dataset (datasets.{dataset_key}.format: raw); "
            f"got format='{dataset_cfg.get('format')}'."
        )
        return

    sampling_rate = float(dataset_cfg.get("sampling_rate", 128.0))

    # -----------------------------
    # 1) Load windowed EEG
    # -----------------------------
    win_cfg = phase2_cfg.get("windowing", {})
    window_seconds = float(win_cfg.get("window_seconds", 2.0))
    step_seconds = float(win_cfg.get("step_seconds", 0.5))

    window_size_samples = max(1, int(round(window_seconds * sampling_rate)))
    # Convert step_seconds into overlap fraction in [0, 1)
    if step_seconds <= 0 or step_seconds >= window_seconds:
        overlap = 0.5
    else:
        overlap = 1.0 - (step_seconds / window_seconds)

    logger.info(
        f"[Phase-2] Loading windowed EEG (window={window_seconds}s, step={step_seconds}s, "
        f"window_size={window_size_samples} samples, overlap={overlap:.2f})"
    )

    try:
        X_win, y_win = load_windowed_eeg(
            config,
            window_size=window_size_samples,
            overlap=overlap,
        )
    except Exception as e:
        logger.error(f"[Phase-2] Failed to load windowed EEG: {e}")
        return

    if X_win.shape[0] == 0:
        logger.error("[Phase-2] No windows produced from raw EEG; check window_size/overlap.")
        return

    logger.info(f"[Phase-2] Windowed EEG loaded: X_win{X_win.shape}, y_win{y_win.shape}")

    # -----------------------------
    # 2) Time-frequency representation (STFT)
    # -----------------------------
    tf_cfg = phase2_cfg.get("time_frequency", {})
    try:
        X_tf, freqs, times_tf = stft_time_frequency(
            windows=X_win,
            fs=sampling_rate,
            nperseg=int(tf_cfg.get("nperseg", 128)),
            noverlap=int(tf_cfg.get("noverlap", 96)),
            nfft=int(tf_cfg.get("nfft", 256)),
            log_power=bool(tf_cfg.get("log_power", True)),
        )
    except Exception as e:
        logger.error(f"[Phase-2] Failed to compute STFT representation: {e}")
        return

    # X_tf: (batch, channels, freq, frames) -> (batch, freq, frames, channels)
    X_tf_cl = np.transpose(X_tf, (0, 2, 3, 1))
    logger.info(f"[Phase-2] Time-frequency tensor shape (channels-last): {X_tf_cl.shape}")

    # -----------------------------
    # 3) Load deep model for inference
    # -----------------------------
    model_cfg = phase2_cfg.get("model", {})
    model_path = model_cfg.get("load_path")
    if not model_path:
        logger.error(
            "[Phase-2] No model_path configured (phase2.model.load_path is null). "
            "Train and save a deep model, then set this path."
        )
        return

    # Determine class names:
    #   - Prefer explicit phase2.model.class_names
    #   - Fallback to emotion_to_command keys (if provided)
    class_names = model_cfg.get("class_names")
    if not class_names:
        emo_map = phase2_cfg.get("emotion_to_command", {}) or {}
        class_names = list(emo_map.keys())
        logger.info(
            "[Phase-2] Using emotion_to_command keys as class_names: "
            f"{class_names}"
        )

    inf_cfg = InferenceConfig(
        model_path=str(model_path),
        class_names=list(class_names),
        batch_size=32,
    )
    try:
        engine = StreamingInferenceEngine(inf_cfg)
    except Exception as e:
        logger.error(f"[Phase-2] Failed to initialize StreamingInferenceEngine: {e}")
        return

    # -----------------------------
    # 4) Emotion → Action mapping
    # -----------------------------
    raw_mapping = phase2_cfg.get("emotion_to_command", {}) or {}
    # Adapt config schema (command/payload) to mapper schema (name/params)
    mapper_config = {}
    for emo, spec in raw_mapping.items():
        if not isinstance(spec, dict):
            continue
        name = spec.get("name") or spec.get("command")
        params = spec.get("params") or spec.get("payload") or {}
        if name:
            mapper_config[str(emo).lower()] = {"name": name, "params": params}

    emo_mapper = EmotionToActionMapper(mapper_config)

    # -----------------------------
    # 5) IoT client (HTTP/MQTT)
    # -----------------------------
    iot_cfg_raw = phase2_cfg.get("iot", {}) or {}
    iot_enabled = bool(iot_cfg_raw.get("enabled", False))
    iot_client = None
    if iot_enabled:
        iot_cfg = IoTClientConfig(
            mode=iot_cfg_raw.get("mode", "http"),
            base_url=str(iot_cfg_raw.get("base_url", "http://127.0.0.1:8080")),
            http_path=str(iot_cfg_raw.get("command_path", "/command")),
            timeout_seconds=float(iot_cfg_raw.get("timeout_seconds", 2.0)),
            mqtt_broker=str(iot_cfg_raw.get("mqtt_broker", "127.0.0.1")),
            mqtt_port=int(iot_cfg_raw.get("mqtt_port", 1883)),
            mqtt_topic=str(iot_cfg_raw.get("mqtt_topic", "bci/hand/command")),
        )
        iot_client = IoTClient(iot_cfg)
        logger.info(
            f"[Phase-2] IoT client initialized (mode={iot_cfg.mode})"
        )
    else:
        logger.info("[Phase-2] IoT client disabled (phase2.iot.enabled: false)")

    # -----------------------------
    # 6) Streaming-style inference loop (demo)
    # -----------------------------
    logger.info("[Phase-2] Starting streaming-style inference over windows...")
    n_samples = X_tf_cl.shape[0]
    labels_seen = {}
    reset_phase2_session_counters()

    for i in range(n_samples):
        window_tf = X_tf_cl[i]
        t0 = time.perf_counter()
        label, conf, _ = engine.predict(window_tf)
        inf_ms = (time.perf_counter() - t0) * 1000.0
        flat_prev = np.asarray(window_tf).reshape(-1)[:16].tolist()
        try:
            apply_phase2_frame(
                emotion=str(label),
                confidence=float(conf),
                inference_time_ms=float(inf_ms),
                feature_snapshot=[float(x) for x in flat_prev],
                eeg_snapshot=[float(x) for x in flat_prev],
                top_features=[],
                mapped_command_preview=None,
                write_emotion=False,
            )
        except Exception:
            pass

        # Count predictions for simple summary
        labels_seen[label] = labels_seen.get(label, 0) + 1

        # Trigger automation bridge (emotion -> action -> IoT), if configured.
        # NOTE: This is a demo / inference-only path; no training or LOSOCV logic
        # is affected.
        if automation is not None:
            automation.handle_emotion(
                str(label), confidence=float(conf), inference_time_ms=float(inf_ms)
            )
        else:
            pl = str(label)
            prev_emo = rt_get_state().get("last_emotion")
            rt_update_emotion(pl)
            cmd = emo_mapper.map_emotion(label)
            cn = cmd.name if cmd is not None else None
            rt_append_transition(prev_emo, pl, cn)
            rt_append_log(
                pl,
                cn,
                log_type="emotion",
                confidence=float(conf),
                inference_time_ms=float(inf_ms),
            )
            if cmd and iot_client is not None:
                result = iot_client.send_command(cmd.name, cmd.params)
                if not result.get("ok", False):
                    logger.warning(
                        f"[Phase-2] IoT send failed for command={cmd.name}: {result.get('error')}"
                    )

        if (i + 1) % 50 == 0:
            logger.info(
                f"[Phase-2] Processed {i+1}/{n_samples} windows "
                f"(latest: {label} @ {conf:.2f})"
            )

    logger.info("[Phase-2] Inference completed over all windows.")
    logger.info(f"[Phase-2] Label counts: {labels_seen}")

    print(
        f"\n[Phase-2 Raw] Deep model used: {model_path}\n"
        "[Phase-2 Raw] Classical / LOSOCV metrics (if any) from disk:\n"
    )
    print_saved_metrics_summary_from_disk()


def _rf_estimator_for_importances(model: Any) -> Any:
    if hasattr(model, "named_steps"):
        return model.named_steps.get("clf", model)
    return model


def _top_rf_features_for_sample(
    model: Any, x_scaled_row: np.ndarray, k: int = 5
) -> List[Dict[str, Any]]:
    """Global RF importances with per-sample scaled value sign (dashboard XAI)."""
    est = _rf_estimator_for_importances(model)
    imp = getattr(est, "feature_importances_", None)
    if imp is None or len(imp) != len(x_scaled_row):
        return []
    top_idx = np.argsort(imp)[::-1][:k]
    out: List[Dict[str, Any]] = []
    for i in top_idx:
        i_int = int(i)
        v = float(x_scaled_row[i_int])
        out.append(
            {
                "feature": f"feature_{i_int}",
                "importance": float(imp[i_int]),
                "sample_value": v,
                "arrow": "↑" if v >= 0 else "↓",
            }
        )
    return out


def run_phase2_inference_server(config: dict) -> None:
    """
    Phase-2 inference server for tabular features.
    Loads model+scaler once and exposes a predict() API for the dashboard.
    No streaming, no terminal prints; only runtime_state updates.
    """
    logger.info("=" * 80)
    logger.info("Starting Phase-2 INFERENCE SERVER (tabular features)")
    logger.info("=" * 80)

    # 1) Load data to get feature shape and label encoder info
    try:
        X, y, groups, ch_names, class_names, metadata = load_data_with_fallback(config)
        logger.info(f"[Phase-2 Inference Server] Data loaded: X{X.shape}")
    except Exception as e:
        logger.error(f"[Phase-2 Inference Server] Failed to load data: {e}")
        return

    dataset_key = config.get('use_dataset', 'kaggle_temp')
    dataset_cfg = config.get('datasets', {}).get(dataset_key, {})
    data_format = metadata.get('format', dataset_cfg.get('format', 'tabular'))
    if data_format != 'tabular':
        logger.error(
            f"[Phase-2 Inference Server] Expected tabular data, got format='{data_format}'."
        )
        return

    # 2) Load trained model + scaler
    rf_model_path = Path("results/models/random_forest_model.joblib")
    scaler_path = Path("results/models/feature_scaler.joblib")
    if not rf_model_path.exists() or not scaler_path.exists():
        logger.error(
            "[Phase-2 Inference Server] Model/scaler not found. Run Phase-1 training first."
        )
        return

    try:
        rf_model = joblib.load(rf_model_path)
        scaler = joblib.load(scaler_path)
        logger.info("[Phase-2 Inference Server] Model and scaler loaded.")
    except Exception as e:
        logger.error(f"[Phase-2 Inference Server] Failed to load model/scaler: {e}")
        return

    # 3) Load label encoder if available
    cache_dir = Path(config.get('paths', {}).get('cache_dir', 'cache'))
    encoder_path = cache_dir / f"encoder_features_{dataset_key}.joblib"
    label_encoder = None
    if encoder_path.exists():
        try:
            label_encoder = joblib.load(encoder_path)
            logger.info("[Phase-2 Inference Server] Label encoder loaded.")
        except Exception:
            pass

    # 4) Store objects in module-level globals for dashboard import
    global _PHASE2_INFERENCE_MODEL, _PHASE2_INFERENCE_SCALER, _PHASE2_INFERENCE_ENCODER
    _PHASE2_INFERENCE_MODEL = rf_model
    _PHASE2_INFERENCE_SCALER = scaler
    _PHASE2_INFERENCE_ENCODER = label_encoder

    logger.info("[Phase-2 Inference Server] Ready. Dashboard can now import and call predict().")


# -------------------------
# Module-level inference objects
# -------------------------

_PHASE2_INFERENCE_MODEL = None
_PHASE2_INFERENCE_SCALER = None
_PHASE2_INFERENCE_ENCODER = None


def phase2_predict(sample_features: np.ndarray) -> tuple[str, float, float]:
    """
    Predict label, confidence and inference time for a single sample.
    Args:
        sample_features: 1D array of raw (unscaled) features.
    Returns:
        (label, confidence, inference_time_ms)
    """
    if _PHASE2_INFERENCE_MODEL is None or _PHASE2_INFERENCE_SCALER is None:
        raise RuntimeError("Phase-2 inference server not initialized. Call run_phase2_inference_server first.")

    t0 = time.perf_counter()
    x_scaled = _PHASE2_INFERENCE_SCALER.transform(sample_features.reshape(1, -1))
    if hasattr(_PHASE2_INFERENCE_MODEL, "predict_proba"):
        proba = _PHASE2_INFERENCE_MODEL.predict_proba(x_scaled)[0]
        pred_idx = int(np.argmax(proba))
        confidence = float(np.max(proba))
    else:
        pred_idx = int(_PHASE2_INFERENCE_MODEL.predict(x_scaled)[0])
        confidence = 1.0
    inference_ms = (time.perf_counter() - t0) * 1000.0

    if _PHASE2_INFERENCE_ENCODER is not None:
        label = str(_PHASE2_INFERENCE_ENCODER.inverse_transform([pred_idx])[0])
    elif hasattr(_PHASE2_INFERENCE_MODEL, "classes_"):
        label = str(_PHASE2_INFERENCE_MODEL.classes_[pred_idx])
    else:
        label = str(pred_idx)

    return label, confidence, inference_ms


def run_phase2_feature_demo(config: dict,
                            automation: Optional[AutomationController] = None) -> None:
    """
    Phase-2 feature-based automation demo (tabular Kaggle dataset).

    This uses the existing feature-based pipeline:
      - load tabular features via DatasetLoader/load_data_with_fallback
      - load the already-trained classical model + scaler
      - simulate a small real-time stream over a few samples

    No training, LOSOCV, or Phase-1 logic is modified.
    """
    logger.info("=" * 80)
    logger.info("Starting Phase-2 FEATURE DEMO (tabular features + automation)")
    logger.info("=" * 80)

    # Mark pipeline as running in shared runtime state
    set_running(True)

    # 1) Load data using existing fallback loader
    try:
        X, y, groups, ch_names, class_names, metadata = load_data_with_fallback(config)
        logger.info(f"[Phase-2 Feature Demo] Data loaded: X{X.shape}, y{y.shape}")
    except Exception as e:
        logger.error(f"[Phase-2 Feature Demo] Failed to load data: {e}")
        set_running(False)
        return

    dataset_key = config.get('use_dataset', 'kaggle_temp')
    dataset_cfg = config.get('datasets', {}).get(dataset_key, {})
    data_format = metadata.get('format', dataset_cfg.get('format', 'tabular'))
    if data_format != 'tabular':
        logger.error(
            f"[Phase-2 Feature Demo] Expected tabular data, got format='{data_format}'. "
            "This demo is only for pre-extracted feature datasets."
        )
        set_running(False)
        return

    # 2) Load trained classical model + scaler and label encoder
    models_dir = Path(config.get('paths', {}).get('models_dir', 'models'))
    rf_model_path = Path("results/models/random_forest_model.joblib")
    scaler_path = Path("results/models/feature_scaler.joblib")

    # Fallback to models_dir if needed
    if not rf_model_path.exists():
        rf_model_path = models_dir / "random_forest_model.joblib"
    if not scaler_path.exists():
        scaler_path = models_dir / "feature_scaler.joblib"

    if not rf_model_path.exists() or not scaler_path.exists():
        logger.error(
            "[Phase-2 Feature Demo] Trained model and/or scaler not found. "
            "Run the Phase-1 training pipeline first to generate them."
        )
        set_running(False)
        return

    try:
        rf_model = joblib.load(rf_model_path)
        scaler = joblib.load(scaler_path)
        logger.info(
            f"[Phase-2 Feature Demo] Loaded model from {rf_model_path} and "
            f"scaler from {scaler_path}"
        )
    except Exception as e:
        logger.error(f"[Phase-2 Feature Demo] Failed to load model/scaler: {e}")
        set_running(False)
        return

    # Load label encoder from cache (consistent with DatasetLoader)
    cache_dir = Path(config.get('paths', {}).get('cache_dir', 'cache'))
    encoder_path = cache_dir / f"encoder_features_{dataset_key}.joblib"
    label_encoder = None
    if encoder_path.exists():
        try:
            label_encoder = joblib.load(encoder_path)
            logger.info(f"[Phase-2 Feature Demo] Loaded label encoder from {encoder_path}")
        except Exception as e:
            logger.warning(f"[Phase-2 Feature Demo] Failed to load label encoder: {e}")
    else:
        logger.warning(
            f"[Phase-2 Feature Demo] Label encoder not found at {encoder_path}; "
            "will use raw model classes."
        )

    # 3) Prepare a small "stream" of samples (e.g., first 20–30)
    n_stream = min(30, X.shape[0])
    X_stream = X[:n_stream]

    # Apply the same feature scaling used in Phase-1
    try:
        X_stream_scaled = scaler.transform(X_stream)
    except Exception as e:
        logger.error(f"[Phase-2 Feature Demo] Failed to scale features: {e}")
        set_running(False)
        return

    logger.info(f"[Phase-2 Feature Demo] Starting simulated real-time stream over {n_stream} samples.")

    reset_phase2_session_counters()

    # 4) Simulate real-time predictions
    for idx in range(n_stream):
        x_unscaled_row = X_stream[idx]
        x_scaled_row = X_stream_scaled[idx]
        x_sample = X_stream_scaled[idx : idx + 1]
        t_infer = time.perf_counter()
        confidence = 1.0
        try:
            if hasattr(rf_model, "predict_proba"):
                proba = rf_model.predict_proba(x_sample)[0]
                pred_idx = int(np.argmax(proba))
                confidence = float(np.max(proba))
            else:
                pred_idx = int(rf_model.predict(x_sample)[0])
        except Exception as e:
            logger.error(f"[Phase-2 Feature Demo] Prediction failed at index {idx}: {e}")
            continue
        inference_ms = (time.perf_counter() - t_infer) * 1000.0

        # Map index to label
        if label_encoder is not None:
            predicted_label = label_encoder.inverse_transform([pred_idx])[0]
        elif hasattr(rf_model, "classes_"):
            predicted_label = rf_model.classes_[pred_idx]
        else:
            predicted_label = str(pred_idx)

        plabel = str(predicted_label)
        top_feats = _top_rf_features_for_sample(rf_model, x_scaled_row, k=5)
        raw_preview = [float(v) for v in np.asarray(x_unscaled_row).flat[:16]]
        feat_preview = [float(v) for v in np.asarray(x_scaled_row).flat[:16]]

        cmd_preview: Optional[str] = None
        if automation is not None:
            mapped = automation._mapper.map_emotion(plabel)
            cmd_preview = mapped.name if mapped is not None else None

        apply_phase2_frame(
            emotion=plabel,
            confidence=confidence,
            inference_time_ms=inference_ms,
            feature_snapshot=feat_preview,
            eeg_snapshot=raw_preview,
            top_features=top_feats,
            mapped_command_preview=cmd_preview,
            write_emotion=False,
        )

        # 5) No terminal prints; dashboard will read runtime_state.json

        # 6) Trigger automation if available (updates emotion, transitions, optional IoT)
        if automation is not None:
            automation.handle_emotion(
                plabel, confidence=confidence, inference_time_ms=inference_ms
            )
        else:
            prev_emo = rt_get_state().get("last_emotion")
            rt_update_emotion(plabel)
            rt_append_transition(prev_emo, plabel, cmd_preview)
            rt_append_log(
                plabel,
                cmd_preview,
                log_type="emotion",
                confidence=confidence,
                inference_time_ms=inference_ms,
            )

        logger.info(
            f"[Phase-2 Feature Demo] sample={idx} emotion={plabel} "
            f"confidence={confidence:.4f} inference_ms={inference_ms:.3f}"
        )

        # Small delay to keep the demo readable
        time.sleep(0.1)

    # Mark pipeline as stopped
    set_running(False)


# =========================
# MAIN PIPELINE FUNCTION
# =========================

def main():
    """Main pipeline execution function"""
    start_time = time.time()
    
    print("\n" + "="*80)
    print("EEG EMOTION RECOGNITION PIPELINE")
    print("Research-Grade Evaluation with Comprehensive Metrics")
    print("="*80 + "\n")
    
    logger.info("="*80)
    logger.info("Starting EEG Emotion Recognition Pipeline")
    logger.info("="*80)
    
    # Setup output directories
    setup_output_directories()
    
    # Load configuration
    config_path = "config.yaml"
    try:
        config = load_config(config_path)
        logger.info(f"Loaded configuration from {config_path}")
    except Exception as e:
        logger.error(f"Failed to load config: {e}")
        return

    # Initialize automation controller (Phase-2 / demo bridge)
    phase2_cfg = config.get("phase2", {}) or {}
    iot_cfg_raw = phase2_cfg.get("iot", {}) or {}
    control_cfg = phase2_cfg.get("control", {}) or {}
    iot_cfg = IoTClientConfig(
        mode=iot_cfg_raw.get("mode", "http"),
        base_url=str(iot_cfg_raw.get("base_url", "http://127.0.0.1:8080")),
        http_path=str(iot_cfg_raw.get("command_path", "/command")),
        timeout_seconds=float(iot_cfg_raw.get("timeout_seconds", 2.0)),
        mqtt_broker=str(iot_cfg_raw.get("mqtt_broker", "127.0.0.1")),
        mqtt_port=int(iot_cfg_raw.get("mqtt_port", 1883)),
        mqtt_topic=str(iot_cfg_raw.get("mqtt_topic", "bci/hand/command")),
    )
    raw_mapping = phase2_cfg.get("emotion_to_command", {}) or {}
    mapper_config = {}
    for emotion, spec in raw_mapping.items():
        if not isinstance(spec, dict):
            continue
        name = spec.get("name") or spec.get("command")
        params = spec.get("params") or spec.get("payload") or {}
        if name:
            mapper_config[str(emotion).lower()] = {"name": name, "params": params}

    automation = AutomationController(
        enabled=bool(config.get("device_control", False)),
        emotion_mapping=mapper_config,
        iot_config=iot_cfg if bool(iot_cfg_raw.get("enabled", False)) else None,
        command_cooldown_seconds=float(control_cfg.get("command_cooldown_seconds", 0.75)),
        deduplicate_commands=bool(control_cfg.get("deduplicate_commands", True)),
    )

    # Phase-2 routing (feature-based vs raw EEG) BEFORE any training/evaluation
    pipeline_type = config.get("pipeline_type", "phase1").lower()
    dataset_key = config.get("use_dataset")
    dataset_cfg = config["datasets"][dataset_key]
    dataset_format = dataset_cfg.get("format", "tabular")

    # ---- Phase-2 feature-based inference server (tabular datasets) ----
    if pipeline_type == "phase2" and dataset_format == "tabular":
        logger.info("[Phase-2] Starting inference server for dashboard.")
        run_phase2_inference_server(config)
        return

    # ---- Phase-2 raw EEG realtime demo ----
    if pipeline_type == "phase2" and dataset_format == "raw":
        logger.info("[Phase-2] Running raw EEG realtime demo.")
        run_phase2_realtime_pipeline(config, automation=automation)
        return

    # Load dataset configuration (Phase-1 baseline path)
    dataset_config = dataset_cfg

    # Initialize evaluators
    evaluator = ResearchEvaluator(
        results_dir="results", 
        random_state=dataset_config.get('random_state', 42)
    )
    hp_logger = HyperparameterLogger(results_dir="results")
    
    # Load data with fallback
    logger.info("="*50)
    logger.info("STAGE 1: DATA LOADING")
    logger.info("="*50)
    try:
        X, y, groups, ch_names, class_names, metadata = load_data_with_fallback(config)
        logger.info(f"✓ Data loaded successfully")
        logger.info(f"  Shape: {X.shape}")
        logger.info(f"  Classes: {class_names}")
        logger.info(f"  Source: {metadata.get('source', 'unknown')}")
        logger.info(f"  Format: {metadata.get('format', 'unknown')}")
    except Exception as e:
        logger.error(f"Failed to load data: {e}")
        return
    
    # Determine data format and processing path
    data_format = metadata.get('format', dataset_config.get('format', 'tabular'))
    use_deep_learning = config.get('models', {}).get('eegnet', False)
    advanced_preprocessing = config.get('global', {}).get('advanced_preprocessing', False)

    # Evaluation configuration
    evaluation_cfg = config.get('evaluation', {})
    losocv_only = evaluation_cfg.get('mode', '').lower() == 'losocv' or evaluation_cfg.get('losocv_only', False)

    # PURE LOSOCV path: no global train-test split, subject-independent evaluation only
    if losocv_only:
        logger.info("=" * 50)
        logger.info("SUBJECT-INDEPENDENT EVALUATION: PURE LOSOCV (no train-test split)")
        logger.info("=" * 50)

        if groups is None:
            logger.error("PURE LOSOCV requires subject/group IDs, but 'groups' is None.")
            return

        # Deep learning path is not yet refactored for pure LOSOCV; use traditional ML only
        use_deep_learning = False
        advanced_preprocessing = False

        all_results = run_pure_losocv_evaluation(
            X=X,
            y=y,
            groups=groups,
            data_format=data_format,
            config=config,
            evaluator=evaluator,
            ch_names=ch_names,
            class_names=class_names,
            metadata=metadata,
        )

        # =========================
        # SAVE RESULTS AND REPORTS (LOSOCV)
        # =========================

        evaluator.save_evaluation_report(all_results, 'final_evaluation_report_losocv.json')

        # Save configuration used
        with open("results/reports/config_used_losocv.yaml", 'w') as f:
            yaml.dump(config, f)
        logger.info("✓ Saved configuration to results/reports/config_used_losocv.yaml")

        # Save metadata
        metadata['execution_time_seconds'] = time.time() - start_time
        metadata['timestamp'] = datetime.now().isoformat()
        metadata['evaluation_method'] = 'LOSOCV'
        with open("results/reports/metadata_losocv.json", 'w') as f:
            json.dump(metadata, f, indent=2)
        logger.info("✓ Saved metadata to results/reports/metadata_losocv.json")

        # Metrics summary (LOSOCV only)
        metrics_summary = {
            'timestamp': datetime.now().isoformat(),
            'execution_time_seconds': metadata['execution_time_seconds'],
            'models_trained': list(all_results.keys()),
            'data_info': {
                'source': metadata.get('source', 'unknown'),
                'format': metadata.get('format', 'unknown'),
                'n_samples': len(X),
                'n_classes': len(class_names),
                'class_names': class_names,
            },
            'results': all_results,
            'evaluation_method': 'Subject-independent LOSOCV',
        }

        with open("results/reports/metrics_summary_losocv.json", 'w') as f:
            json.dump(metrics_summary, f, indent=2)
        logger.info("✓ Saved metrics summary to results/reports/metrics_summary_losocv.json")

        # -------------------------
        # EXPORT FINAL DEPLOYMENT MODEL (Phase-2)
        # -------------------------
        try:
            # Fit scaler on the FULL dataset (tabular feature space)
            export_scaler = StandardScaler()
            X_scaled_full = export_scaler.fit_transform(X)

            # Reuse the fixed RandomForest hyperparameters from LOSOCV
            rf_params_fixed = {
                'n_estimators': 200,
                'max_depth': 10,
                'min_samples_split': 5,
                'min_samples_leaf': 2,
                'max_features': 'sqrt',
                'bootstrap': True,
                'random_state': dataset_config.get('random_state', 42),
            }
            export_rf = RandomForestClassifier(**rf_params_fixed)
            export_rf.fit(X_scaled_full, y)

            # Persist model & scaler
            joblib.dump(export_rf, "results/models/random_forest_model.joblib")
            joblib.dump(export_scaler, "results/models/feature_scaler.joblib")
            logger.info("[Export] Saved deployment RandomForest model and scaler.")
        except Exception as e:
            logger.error(f"[Export] Failed to export deployment model: {e}")

        execution_time = time.time() - start_time

        prod_candidates = {
            k: v
            for k, v in all_results.items()
            if isinstance(v, dict)
            and v.get("mean_accuracy") is not None
            and "dummy" not in k.lower()
            and "label_shuffled" not in k.lower()
            and "labelshuffled" not in k.lower()
        }
        footer_losocv: List[str] = [
            f"Execution time: {execution_time:.2f} s ({execution_time/60:.2f} min) | Data format: {data_format}",
            "Artifacts: results/models/ | results/figures/ | results/reports/",
            "Finalized for deployment: RandomForest (fixed LOSOCV hyperparameters), retrained on FULL dataset",
            "  → results/models/random_forest_model.joblib",
            "  → results/models/feature_scaler.joblib",
        ]
        if prod_candidates:
            best_k, best_v = max(
                prod_candidates.items(),
                key=lambda item: float(item[1].get("mean_accuracy") or 0.0),
            )
            ma = float(best_v.get("mean_accuracy") or 0.0)
            mf = float(best_v.get("mean_f1") or 0.0)
            footer_losocv.append(
                f"Best production candidate (mean LOSOCV): {best_k} | acc={ma:.4f} | mean F1={mf:.4f}"
            )

        print_models_evaluation_summary(all_results, evaluation_mode="LOSOCV", footer_lines=footer_losocv)

        print("=" * 80)
        print("PIPELINE EXECUTION COMPLETE (PURE LOSOCV)")
        print("=" * 80 + "\n")

        logger.info("=" * 80)
        logger.info(f"Pipeline (PURE LOSOCV) completed successfully in {execution_time:.2f} seconds")
        return

    # =========================
    # PROCESSING BASED ON DATA FORMAT
    # =========================

    logger.info("="*50)
    logger.info("STAGE 2: PREPROCESSING")
    logger.info("="*50)
    
    if data_format == 'raw':
        # RAW EEG TIME-SERIES DATA
        logger.info("Processing raw EEG time-series data...")
        
        # Basic preprocessing (bandpass filter)
        bp_params = dataset_config.get('preprocessing', {}).get('bandpass', {})
        try:
            X = bandpass_filter(
                X,
                lowcut=bp_params.get('lowcut', 1),
                highcut=bp_params.get('highcut', 50),
                fs=metadata.get('sampling_rate', dataset_config.get('sampling_rate', 128)),
                order=bp_params.get('order', 5)
            )
            logger.info("✓ Applied bandpass filter")
        except Exception as e:
            logger.warning(f"Bandpass filter failed: {e}")
        
        # Advanced preprocessing (denoising, augmentation) if enabled
        if advanced_preprocessing and DEEP_LEARNING_AVAILABLE:
            logger.info("Applying advanced preprocessing (denoising, augmentation)...")
            try:
                if groups is not None:
                    X, y, groups = preprocess_raw_eeg(X, y, groups, config)
                else:
                    X, y = preprocess_raw_eeg(X, y, None, config)
                logger.info("✓ Applied advanced preprocessing")
            except Exception as e:
                logger.warning(f"Advanced preprocessing failed: {e}")
        
        # For deep learning: use raw time-series directly
        if use_deep_learning and DEEP_LEARNING_AVAILABLE:
            logger.info("Using raw time-series for deep learning...")
            # Ensure correct shape: (n_samples, n_channels, n_times)
            if len(X.shape) == 2:
                X = X.reshape(X.shape[0], 1, X.shape[1])
            
            # Train-test split for time-series
            if groups is not None:
                from sklearn.model_selection import GroupShuffleSplit
                gss = GroupShuffleSplit(n_splits=1, test_size=dataset_config.get('test_size', 0.2), 
                                       random_state=dataset_config.get('random_state', 42))
                train_idx, test_idx = next(gss.split(X, y, groups))
                X_train, X_test = X[train_idx], X[test_idx]
                y_train, y_test = y[train_idx], y[test_idx]
                groups_train, groups_test = groups[train_idx], groups[test_idx]
            else:
                X_train, X_test, y_train, y_test = train_test_split(
                    X, y,
                    test_size=dataset_config.get('test_size', 0.2),
                    random_state=dataset_config.get('random_state', 42),
                    stratify=y
                )
                groups_train, groups_test = None, None
            
            # No scaling needed for deep learning (handled internally)
            X_train_scaled, X_test_scaled = X_train, X_test
            scaler = None
        else:
            # For traditional ML: extract features
            logger.info("Extracting features for traditional ML...")
            from ..modules.feature_extraction import extract_features
            sampling_rate = metadata.get('sampling_rate', dataset_config.get('sampling_rate', 128))
            global_config = config.get('global', {})
            
            features = extract_features(
                eeg_data=X,
                dataset_format='raw',
                fs=sampling_rate,
                include_bandpower=global_config.get('include_bandpower', True),
                include_stft=global_config.get('include_stft', False),
                include_entropy=global_config.get('include_entropy', False),
                include_wavelet=global_config.get('include_wavelet', False),
                normalize=global_config.get('per_channel_normalization', True)
            )
            logger.info(f"✓ Extracted features: {features.shape}")
            
            # Train-test split
            if groups is not None:
                from sklearn.model_selection import GroupShuffleSplit
                gss = GroupShuffleSplit(n_splits=1, test_size=dataset_config.get('test_size', 0.2),
                                       random_state=dataset_config.get('random_state', 42))
                train_idx, test_idx = next(gss.split(features, y, groups))
                X_train, X_test = features[train_idx], features[test_idx]
                y_train, y_test = y[train_idx], y[test_idx]
                groups_train, groups_test = groups[train_idx], groups[test_idx]
            else:
                X_train, X_test, y_train, y_test = train_test_split(
                    features, y,
                    test_size=dataset_config.get('test_size', 0.2),
                    random_state=dataset_config.get('random_state', 42),
                    stratify=y
                )
                groups_train, groups_test = None, None
            
            # Feature scaling
            scaler = StandardScaler()
            X_train_scaled = scaler.fit_transform(X_train)
            X_test_scaled = scaler.transform(X_test)
            
            # Save scaler
            joblib.dump(scaler, "results/models/feature_scaler.joblib")
    
    else:
        # TABULAR DATA (pre-extracted features)
        logger.info("Processing tabular data (pre-extracted features)...")
        features = X
        logger.info(f"Using pre-extracted features: {features.shape}")
        
        # Train-test split
        if groups is not None:
            from sklearn.model_selection import GroupShuffleSplit
            gss = GroupShuffleSplit(n_splits=1, test_size=dataset_config.get('test_size', 0.2),
                                   random_state=dataset_config.get('random_state', 42))
            train_idx, test_idx = next(gss.split(features, y, groups))
            X_train, X_test = features[train_idx], features[test_idx]
            y_train, y_test = y[train_idx], y[test_idx]
            groups_train, groups_test = groups[train_idx], groups[test_idx]
        else:
            X_train, X_test, y_train, y_test = train_test_split(
                features, y,
                test_size=dataset_config.get('test_size', 0.2),
                random_state=dataset_config.get('random_state', 42),
                stratify=y
            )
            groups_train, groups_test = None, None
        
        # Feature scaling
        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train)
        X_test_scaled = scaler.transform(X_test)
        
        # Save scaler for inference
        joblib.dump(scaler, "results/models/feature_scaler.joblib")
    
    # =========================
    # MODEL TRAINING
    # =========================
    
    logger.info("="*50)
    logger.info("STAGE 3: MODEL TRAINING")
    logger.info("="*50)
    
    models_to_train = config.get('models', {})
    all_results = {}
    training_histories = {}
    
    # Train deep learning model if requested
    if use_deep_learning and DEEP_LEARNING_AVAILABLE and data_format == 'raw':
        try:
            eegnet_model, eegnet_metrics = train_eegnet_model(
                X_train_scaled, y_train, X_test_scaled, y_test,
                groups_train=groups_train, groups_test=groups_test,
                config=config, evaluator=evaluator, class_names=class_names
            )
            all_results['eegnet'] = eegnet_metrics
            if 'training_history' in eegnet_metrics:
                training_histories['eegnet'] = eegnet_metrics['training_history']
            
            # Generate predictions for visualization
            if isinstance(eegnet_model, tf.keras.Model):
                y_pred_eegnet = np.argmax(eegnet_model.predict(X_test_scaled[..., np.newaxis] if len(X_test_scaled.shape) == 3 else X_test_scaled.reshape(X_test_scaled.shape[0], 1, X_test_scaled.shape[1], 1)), axis=1)
            else:
                y_pred_eegnet = eegnet_model.predict(X_test_scaled)
            
            # Generate plots
            generate_all_plots(
                X_test_scaled, y_test, y_pred_eegnet, class_names, ch_names,
                training_history=training_histories.get('eegnet'),
                model_name="EEGNet", metadata=metadata
            )
        except Exception as e:
            logger.error(f"EEGNet training failed: {e}")
            logger.info("Continuing with traditional ML models...")
    
    # Train traditional ML models
    if models_to_train.get('random_forest', True):
        rf_model = RandomForestClassifier(random_state=dataset_config.get('random_state', 42))
        # Use rf_params from config if available, otherwise use default
        rf_params_config = config.get('models', {}).get('rf_params', {})
        if rf_params_config:
            # Convert config values to proper types
            rf_params = {}
            if 'n_estimators' in rf_params_config:
                rf_params['n_estimators'] = rf_params_config['n_estimators']
            if 'max_depth' in rf_params_config:
                # Handle None values in YAML (null becomes None)
                max_depth_vals = [None if v is None or (isinstance(v, str) and v.lower() == 'null') else v 
                                 for v in rf_params_config['max_depth']]
                rf_params['max_depth'] = max_depth_vals
            if 'min_samples_split' in rf_params_config:
                rf_params['min_samples_split'] = rf_params_config['min_samples_split']
            if 'min_samples_leaf' in rf_params_config:
                rf_params['min_samples_leaf'] = rf_params_config['min_samples_leaf']
            if 'bootstrap' in rf_params_config:
                rf_params['bootstrap'] = rf_params_config['bootstrap']
            logger.info(f"Using RF hyperparameters from config: {rf_params}")
        else:
            # Default hyperparameter grid
            rf_params = {
                'n_estimators': [100, 200],
                'max_depth': [None, 10, 20],
                'min_samples_split': [2, 5],
                'min_samples_leaf': [1, 2]
            }
            logger.info(f"Using default RF hyperparameters: {rf_params}")
        
        # Use LOSOCV if groups are available
        use_losocv = (groups_train is not None) and (len(np.unique(groups_train)) > 1)
        
        rf_best, rf_metrics = train_evaluate_model(
            rf_model, rf_params, X_train_scaled, y_train, X_test_scaled, y_test,
            'RandomForest', evaluator, hp_logger, class_names,
            groups_train=groups_train, groups_test=groups_test, use_losocv=use_losocv
        )
        all_results['random_forest'] = rf_metrics
        
        # Generate predictions for visualization
        # For LOSOCV, use all data; otherwise use test set
        if use_losocv and groups_train is not None:
            # Use a sample for visualization (first 100 samples)
            viz_indices = np.arange(min(100, len(X_train_scaled)))
            X_viz = X_train_scaled[viz_indices] if len(X_train_scaled) > 0 else X_test_scaled[:100]
            y_viz = y_train[viz_indices] if len(y_train) > 0 else y_test[:100]
            y_pred_viz = rf_best.predict(X_viz)
        else:
            X_viz = X_test_scaled
            y_viz = y_test
            y_pred_viz = rf_best.predict(X_test_scaled)
        
        # Generate plots
        generate_all_plots(
            X_viz, y_viz, y_pred_viz, class_names, ch_names,
            model_name="RandomForest", metadata=metadata
        )
        
        # Feature importance for Random Forest
        if hasattr(rf_best, 'feature_importances_'):
            try:
                logger.info("  - Generating feature importance plot...")
                plot_feature_importance(
                    rf_best.feature_importances_,
                    feature_names=ch_names[:len(rf_best.feature_importances_)] if len(ch_names) == len(rf_best.feature_importances_) else None,
                    save_path=Path("results/figures/randomforest_feature_importance.png")
                )
                logger.info("    ✓ Saved feature importance plot")
            except Exception as e:
                logger.warning(f"    ✗ Could not generate feature importance: {e}")
    
    if models_to_train.get('xgboost', True):
        xgb_model = XGBClassifier(
            use_label_encoder=False,
            eval_metric='mlogloss',
            random_state=dataset_config.get('random_state', 42)
        )
        # Use xgb_params from config if available, otherwise use default
        xgb_params_config = config.get('models', {}).get('xgb_params', {})
        if xgb_params_config:
            xgb_params = xgb_params_config.copy()
            logger.info(f"Using XGBoost hyperparameters from config: {xgb_params}")
        else:
            # Default hyperparameter grid
            xgb_params = {
                'n_estimators': [100, 200],
                'max_depth': [3, 6, 9],
                'learning_rate': [0.01, 0.1],
                'subsample': [0.8, 1.0]
            }
            logger.info(f"Using default XGBoost hyperparameters: {xgb_params}")
        
        xgb_best, xgb_metrics = train_evaluate_model(
            xgb_model, xgb_params, X_train_scaled, y_train, X_test_scaled, y_test,
            'XGBoost', evaluator, hp_logger, class_names
        )
        all_results['xgboost'] = xgb_metrics
        
        # Generate predictions for visualization
        y_pred_xgb = xgb_best.predict(X_test_scaled)
        
        # Generate plots
        generate_all_plots(
            X_test_scaled, y_test, y_pred_xgb, class_names, ch_names,
            model_name="XGBoost", metadata=metadata
        )
    
    # =========================
    # SAVE RESULTS AND REPORTS
    # =========================
    
    logger.info("="*50)
    logger.info("STAGE 4: SAVING RESULTS")
    logger.info("="*50)
    
    # Save final evaluation report
    evaluator.save_evaluation_report(all_results, 'final_evaluation_report')
    
    # Save configuration used
    with open("results/reports/config_used.yaml", 'w') as f:
        yaml.dump(config, f)
    logger.info("✓ Saved configuration to results/reports/config_used.yaml")
    
    # Save metadata
    metadata['execution_time_seconds'] = time.time() - start_time
    metadata['timestamp'] = datetime.now().isoformat()
    with open("results/reports/metadata.json", 'w') as f:
        json.dump(metadata, f, indent=2)
    logger.info("✓ Saved metadata to results/reports/metadata.json")
    
    # Save metrics summary
    metrics_summary = {
        'timestamp': datetime.now().isoformat(),
        'execution_time_seconds': time.time() - start_time,
        'models_trained': list(all_results.keys()),
        'data_info': {
            'source': metadata.get('source', 'unknown'),
            'format': metadata.get('format', 'unknown'),
            'n_samples': len(X),
            'n_classes': len(class_names),
            'class_names': class_names
        },
        'results': {k: {m: v for m, v in r.items() if m != 'training_history'} 
                    for k, r in all_results.items()}
    }
    
    with open("results/reports/metrics_summary.json", 'w') as f:
        json.dump(metrics_summary, f, indent=2)
    logger.info("✓ Saved metrics summary to results/reports/metrics_summary.json")
    
    # =========================
    # FINAL SUMMARY
    # =========================
    
    execution_time = time.time() - start_time

    footer_tt: List[str] = [
        f"Execution time: {execution_time:.2f} s ({execution_time/60:.2f} min) | Data format: {data_format}",
        "Artifacts: results/models/ | results/figures/ | results/reports/",
    ]
    if all_results:
        def _acc_of(item: Tuple[str, Any]) -> float:
            r = item[1]
            if not isinstance(r, dict):
                return 0.0
            a = r.get("accuracy", r.get("val_accuracy"))
            return float(a) if a is not None else 0.0

        best_by_acc = max(all_results.items(), key=_acc_of)
        ba = _acc_of(best_by_acc)
        bf1 = best_by_acc[1].get("f1_macro") if isinstance(best_by_acc[1], dict) else None
        footer_tt.append(
            f"Highest test accuracy (this run): {best_by_acc[0]} | accuracy={ba:.4f}"
            + (f" | F1 macro={float(bf1):.4f}" if bf1 is not None else "")
        )
        footer_tt.append(
            "Saved models: results/models/<model>_model.joblib (per trained estimator; see logs above)."
        )

    print_models_evaluation_summary(
        all_results, evaluation_mode="train / validation", footer_lines=footer_tt
    )

    print("=" * 80)
    print("PIPELINE EXECUTION COMPLETE")
    print("=" * 80 + "\n")
    
    logger.info("="*80)
    logger.info(f"Pipeline completed successfully in {execution_time:.2f} seconds")


def run_pure_losocv_evaluation(X, y, groups, data_format, config,
                               evaluator, ch_names, class_names, metadata):
    """Run PURE subject-independent LOSOCV for traditional ML models.

    Leakage-safe LOSOCV pipeline:
      - No global train-test split.
      - All learned preprocessing (feature extraction + scaling) is wrapped
        inside a scikit-learn Pipeline and refit *inside each fold* only on
        the training subjects.
      - The held-out subject’s samples are never used for any fitting step.
    """

    models_to_train = config.get('models', {})
    dataset_key = config.get('use_dataset', 'kaggle_temp')
    dataset_config = config.get('datasets', {}).get(dataset_key, {})
    global_cfg = config.get('global', {})

    all_results: Dict[str, Any] = {}

    # Exclude subjects with extremely few samples (unstable LOSOCV folds)
    unique_subjects, counts = np.unique(groups, return_counts=True)
    too_small = unique_subjects[counts < 2]
    if too_small.size > 0:
        logger.warning(
            f"[LOSOCV] Excluding subjects with <2 samples from evaluation: "
            f"{too_small.tolist()}"
        )
        mask = ~np.isin(groups, too_small)
        X = X[mask]
        y = y[mask]
        groups = groups[mask]

    # Optional deterministic preprocessing for raw data (no learned parameters)
    if data_format == 'raw':
        bp_params = dataset_config.get('preprocessing', {}).get('bandpass', {})
        try:
            X = bandpass_filter(
                X,
                lowcut=bp_params.get('lowcut', 1),
                highcut=bp_params.get('highcut', 50),
                fs=metadata.get('sampling_rate', dataset_config.get('sampling_rate', 128)),
                order=bp_params.get('order', 5),
            )
            logger.info("✓ Applied bandpass filter before LOSOCV")
        except Exception as e:
            logger.warning(f"Bandpass filter failed in LOSOCV path: {e}")

    # =========================
    # RANDOM FOREST (LOSOCV)
    # =========================
    if models_to_train.get('random_forest', True):
        rf_params_fixed = {
            'n_estimators': 200,
            'max_depth': 10,
            'min_samples_split': 5,
            'min_samples_leaf': 2,
            'max_features': 'sqrt',
            'bootstrap': True,
            'random_state': dataset_config.get('random_state', 42),
        }

        if data_format == 'raw':
            fs = metadata.get('sampling_rate', dataset_config.get('sampling_rate', 128))
            feature_extractor = EEGFeatureExtractor(
                fs=fs,
                include_bandpower=global_cfg.get('include_bandpower', True),
                include_stft=global_cfg.get('include_stft', False),
                include_entropy=global_cfg.get('include_entropy', False),
                include_wavelet=global_cfg.get('include_wavelet', False),
                normalize=global_cfg.get('per_channel_normalization', True),
            )

            rf_pipeline = Pipeline([
                ('features', feature_extractor),
                ('scaler', StandardScaler()),
                ('clf', RandomForestClassifier(**rf_params_fixed)),
            ])
        else:
            # Tabular features: only scaling + classifier
            rf_pipeline = Pipeline([
                ('scaler', StandardScaler()),
                ('clf', RandomForestClassifier(**rf_params_fixed)),
            ])

        rf_summary = evaluator.subject_wise_evaluation(
            X=X,
            y=y,
            subjects=groups,
            model=rf_pipeline,
            model_name="RandomForest_LOSOCV",
        )
        all_results['random_forest_losocv'] = rf_summary

        # Confusion matrix & plots using aggregated LOSOCV predictions
        if VISUALIZATION_AVAILABLE and 'y_true' in rf_summary and 'y_pred' in rf_summary:
            y_true_all = np.array(rf_summary['y_true'])
            y_pred_all = np.array(rf_summary['y_pred'])

            try:
                generate_all_plots(
                    X,
                    y_true_all,
                    y_pred_all,
                    class_names,
                    ch_names,
                    training_history=None,
                    model_name="RandomForest_LOSOCV",
                    metadata=metadata,
                )
            except Exception as e:
                logger.warning(f"Could not generate LOSOCV plots for RandomForest: {e}")

        # --------------------------------------------------------
        # Sanity check (a): Label-shuffle test
        # --------------------------------------------------------
        rng = np.random.RandomState(dataset_config.get('random_state', 42))
        y_shuffled = rng.permutation(y)
        logger.info("[LOSOCV] Running label-shuffle sanity check (should be near chance).")
        rf_shuffle_summary = evaluator.subject_wise_evaluation(
            X=X,
            y=y_shuffled,
            subjects=groups,
            model=rf_pipeline,
            model_name="RandomForest_LOSOCV_LabelShuffled",
        )
        all_results['random_forest_losocv_label_shuffled'] = rf_shuffle_summary

        # --------------------------------------------------------
        # Sanity check (b): Dummy baseline (most_frequent)
        # --------------------------------------------------------
        if data_format == 'raw':
            dummy_pipeline = Pipeline([
                ('features', feature_extractor),
                ('scaler', StandardScaler()),
                ('clf', DummyClassifier(strategy="most_frequent")),
            ])
        else:
            dummy_pipeline = Pipeline([
                ('scaler', StandardScaler()),
                ('clf', DummyClassifier(strategy="most_frequent")),
            ])

        logger.info("[LOSOCV] Running DummyClassifier baseline (most_frequent).")
        dummy_summary = evaluator.subject_wise_evaluation(
            X=X,
            y=y,
            subjects=groups,
            model=dummy_pipeline,
            model_name="Dummy_LOSOCV_most_frequent",
        )
        all_results['dummy_losocv_most_frequent'] = dummy_summary

    # (Optional) Additional models (e.g., XGBoost) could be added here with
    # similarly fixed, conservative hyperparameters and the same LOSOCV pattern.

    return all_results
    logger.info("="*80)

if __name__ == "__main__":
    main()

# ========================================================
# HOW TO SWITCH TO A DIFFERENT DATASET (VERY IMPORTANT)
# ========================================================
# Step 1: Open config.yaml
# Step 2: Under "use_dataset", set the key to your target dataset name.
# Example:
#   use_dataset: deap
#
# Step 3: In the "datasets" section, ensure your target dataset is defined like this:
#   deap:
#     path: data/deap/
#     format: raw
#     sampling_rate: 128
#     test_size: 0.2
#     random_state: 42
#     preprocessing:
#       bandpass:
#         lowcut: 4
#         highcut: 45
#         order: 5
#
# Step 4: Make sure the file/folder exists at the path specified (e.g., data/deap/)
# Step 5: Run run_pipeline.py again.
#
#  If the dataset is "tabular", set format: tabular
#  If the dataset is "raw EEG", set format: raw
