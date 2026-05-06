"""
dl_trainer.py
==============

Training and validation utilities for deep learning models defined in
`modules.dl_models`.

This module focuses on:
  - Loss computation (via compiled Keras model)
  - Optimizer & training loop (model.fit)
  - Metrics: accuracy, precision, recall, F1 (macro)
  - Model checkpoint saving

It is intentionally separate from the classical `model_trainer.py` used for
traditional ML models.
"""

from __future__ import annotations

from typing import Dict, Tuple, Optional

import numpy as np
import tensorflow as tf
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
)


def compute_classification_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
) -> Dict[str, float]:
    """
    Compute standard classification metrics for integer-encoded labels.

    Returns:
        dict with keys:
          - accuracy
          - precision_macro
          - recall_macro
          - f1_macro
    """
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)

    metrics = {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision_macro": float(
            precision_score(y_true, y_pred, average="macro", zero_division=0)
        ),
        "recall_macro": float(
            recall_score(y_true, y_pred, average="macro", zero_division=0)
        ),
        "f1_macro": float(
            f1_score(y_true, y_pred, average="macro", zero_division=0)
        ),
    }
    return metrics


def validate_dl_model(
    model: tf.keras.Model,
    X_val: np.ndarray,
    y_val: np.ndarray,
    batch_size: int = 32,
) -> Dict[str, float]:
    """
    Run validation for a trained model and compute metrics.

    Args:
        model: Trained Keras model (e.g., from `dl_models`).
        X_val: Validation inputs.
        y_val: Validation labels (integer-encoded).
        batch_size: Batch size for prediction.

    Returns:
        metrics dict as produced by `compute_classification_metrics`.
    """
    proba = model.predict(X_val, batch_size=batch_size, verbose=0)
    y_pred = np.argmax(proba, axis=1)
    return compute_classification_metrics(y_val, y_pred)


def train_dl_model(
    model: tf.keras.Model,
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: Optional[np.ndarray] = None,
    y_val: Optional[np.ndarray] = None,
    *,
    batch_size: int = 32,
    epochs: int = 50,
    checkpoint_path: Optional[str] = None,
    early_stopping: bool = True,
    patience: int = 10,
) -> Tuple[tf.keras.Model, Dict[str, float], Dict[str, list]]:
    """
    Train a deep model with optional validation and checkpointing.

    The model is expected to be **compiled** (loss + optimizer) before calling
    this function (e.g., by `dl_models.build_cnn_emotion_model`).

    Args:
        model:
            Compiled Keras model.
        X_train, y_train:
            Training data and integer-encoded labels.
        X_val, y_val:
            Optional validation data. If provided, early stopping and
            checkpointing will monitor validation loss.
        batch_size:
            Batch size for training.
        epochs:
            Maximum number of epochs.
        checkpoint_path:
            If provided, saves model checkpoints to this path using
            `ModelCheckpoint(save_best_only=True, monitor="val_loss")`.
        early_stopping:
            Whether to use early stopping on validation loss.
        patience:
            Number of epochs with no improvement before stopping.

    Returns:
        trained_model:
            The (possibly best) trained model.
        val_metrics:
            Metrics on validation set if provided, otherwise empty dict.
        history:
            Training history (`history.history`), containing lists of metrics
            per epoch (e.g., "loss", "accuracy", "val_loss", "val_accuracy").
    """
    callbacks = []

    if checkpoint_path is not None and X_val is not None and y_val is not None:
        ckpt_cb = tf.keras.callbacks.ModelCheckpoint(
            filepath=checkpoint_path,
            save_best_only=True,
            monitor="val_loss",
            mode="min",
            verbose=1,
        )
        callbacks.append(ckpt_cb)

    if early_stopping and X_val is not None and y_val is not None:
        es_cb = tf.keras.callbacks.EarlyStopping(
            monitor="val_loss",
            mode="min",
            patience=patience,
            restore_best_weights=True,
            verbose=1,
        )
        callbacks.append(es_cb)

    if X_val is not None and y_val is not None:
        history_obj = model.fit(
            X_train,
            y_train,
            validation_data=(X_val, y_val),
            batch_size=batch_size,
            epochs=epochs,
            callbacks=callbacks,
            verbose=1,
        )
    else:
        history_obj = model.fit(
            X_train,
            y_train,
            batch_size=batch_size,
            epochs=epochs,
            callbacks=callbacks,
            verbose=1,
        )

    history = history_obj.history

    # Compute validation metrics if validation data is provided
    val_metrics: Dict[str, float] = {}
    if X_val is not None and y_val is not None:
        val_metrics = validate_dl_model(
            model,
            X_val,
            y_val,
            batch_size=batch_size,
        )

    return model, val_metrics, history

