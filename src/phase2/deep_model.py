from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional

import numpy as np


@dataclass(frozen=True)
class DeepModelSpec:
    """
    Minimal CNN spec over time-frequency tensors.
    """

    class_names: List[str]
    input_freq_bins: int
    input_time_frames: int
    input_channels: int
    learning_rate: float = 1e-3


def _require_tf():
    try:
        import tensorflow as tf  # noqa: F401
    except Exception as e:  # pragma: no cover
        raise ImportError(
            "TensorFlow is required for Phase-2 deep models. "
            "Install it (e.g., `pip install tensorflow`) or keep Phase-2 in inference-only mode."
        ) from e


def build_tf_cnn(spec: DeepModelSpec):
    """
    Build a small CNN for spectrogram-like input: (F, T, C).
    """
    _require_tf()
    import tensorflow as tf

    inputs = tf.keras.Input(
        shape=(spec.input_freq_bins, spec.input_time_frames, spec.input_channels),
        name="tf_input",
    )
    x = tf.keras.layers.Conv2D(16, (3, 3), padding="same", activation="relu")(inputs)
    x = tf.keras.layers.BatchNormalization()(x)
    x = tf.keras.layers.MaxPool2D((2, 2))(x)

    x = tf.keras.layers.Conv2D(32, (3, 3), padding="same", activation="relu")(x)
    x = tf.keras.layers.BatchNormalization()(x)
    x = tf.keras.layers.MaxPool2D((2, 2))(x)

    x = tf.keras.layers.Conv2D(64, (3, 3), padding="same", activation="relu")(x)
    x = tf.keras.layers.GlobalAveragePooling2D()(x)
    x = tf.keras.layers.Dropout(0.3)(x)

    outputs = tf.keras.layers.Dense(len(spec.class_names), activation="softmax", name="proba")(x)
    model = tf.keras.Model(inputs=inputs, outputs=outputs, name="phase2_tf_cnn")
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=spec.learning_rate),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


class Phase2DeepEmotionModel:
    """
    Thin wrapper that standardizes predict() output for Phase-2.
    """

    def __init__(self, model, class_names: List[str]):
        self.model = model
        self.class_names = list(class_names)

    def predict_proba(self, x_tf: np.ndarray) -> np.ndarray:
        """
        Args:
            x_tf: shape (batch, F, T, C)
        """
        # Works for tf.keras.Model; compatible with other libraries if they implement predict()
        proba = self.model.predict(x_tf, verbose=0)
        return np.asarray(proba)

    def predict_label(self, x_tf: np.ndarray) -> str:
        proba = self.predict_proba(x_tf)[0]
        return self.class_names[int(np.argmax(proba))]

