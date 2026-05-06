"""
inference_engine.py
====================

Real-time compatible inference utilities for deep learning EEG emotion models.

Responsibilities:
  - Load a trained deep learning model from disk.
  - Accept streaming EEG windows.
  - Perform fast emotion prediction on each window (or small batches).
  - Return predicted emotion labels (and optionally probabilities).

NOT included here:
  - Any IoT, device control, or mechanical hand logic.
  - Data loading or training loops (see `timeseries_loader`, `tf_representation`,
    and `dl_trainer` for those concerns).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Tuple, Optional, Dict, Any

import logging
import numpy as np
import tensorflow as tf


logger = logging.getLogger(__name__)


@dataclass
class InferenceConfig:
    """
    Configuration for streaming inference.

    Attributes:
        model_path:
            Path to a saved Keras model (e.g., .h5 or SavedModel directory).
        class_names:
            Ordered list of class names corresponding to model output indices.
        batch_size:
            Optional batch size for batched predictions.
    """

    model_path: str
    class_names: List[str]
    batch_size: int = 1


class StreamingInferenceEngine:
    """
    Lightweight wrapper for real-time compatible deep learning inference.

    Expected model input shape:
        (freq_bins, time_frames, channels)   # channels-last

    Typical usage:
        cfg = InferenceConfig(model_path="results/models/cnn_best.h5",
                              class_names=["negative", "neutral", "positive"])
        engine = StreamingInferenceEngine(cfg)
        label, conf, proba = engine.predict(window_tf)
    """

    def __init__(self, config: InferenceConfig):
        self.config = config
        self.model = self._load_model(config.model_path)
        self.class_names = list(config.class_names)

        # Sanity check: number of model outputs vs class names
        try:
            n_outputs = int(self.model.output_shape[-1])
            if len(self.class_names) != n_outputs:
                logger.warning(
                    f"Number of class_names ({len(self.class_names)}) does not "
                    f"match model output dimension ({n_outputs})."
                )
        except Exception:
            logger.debug("Could not infer model output dimension during init.")

    @staticmethod
    def _load_model(path: str) -> tf.keras.Model:
        """
        Load a compiled Keras model from disk.
        """
        logger.info(f"Loading deep learning model from: {path}")
        model = tf.keras.models.load_model(path)
        logger.info("Model loaded successfully for inference.")
        return model

    # ------------------------------------------------------------------ #
    # Public prediction API
    # ------------------------------------------------------------------ #

    def predict(
        self,
        window_tf: np.ndarray,
    ) -> Tuple[str, float, Dict[str, float]]:
        """
        Predict emotion for a single time-frequency EEG window.

        Args:
            window_tf:
                Time-frequency representation for one sample.
                Shape: (freq_bins, time_frames, channels)
                If a batch dimension is present, it must be 1.

        Returns:
            emotion_label: Predicted class name.
            confidence:    Max class probability.
            prob_dict:     Dict[label] = probability (float).
        """
        x = np.asarray(window_tf)
        if x.ndim == 3:
            x = x[None, ...]  # add batch dimension
        elif x.ndim == 4 and x.shape[0] == 1:
            pass  # already (1, F, T, C)
        else:
            raise ValueError(
                f"Expected window_tf shape (F, T, C) or (1, F, T, C), got {x.shape}"
            )

        proba = self.model.predict(x, batch_size=1, verbose=0)[0]
        idx = int(np.argmax(proba))
        confidence = float(proba[idx])

        if 0 <= idx < len(self.class_names):
            label = self.class_names[idx]
        else:
            label = str(idx)

        prob_dict: Dict[str, float] = {}
        for i, p in enumerate(proba):
            if 0 <= i < len(self.class_names):
                name = self.class_names[i]
            else:
                name = str(i)
            prob_dict[name] = float(p)

        return label, confidence, prob_dict

    def predict_batch(
        self,
        windows_tf: np.ndarray,
    ) -> Tuple[List[str], List[float], List[Dict[str, float]]]:
        """
        Predict emotion for a batch of windows.

        Args:
            windows_tf:
                Array with shape (batch, freq_bins, time_frames, channels).

        Returns:
            labels:      List of predicted class names (len == batch).
            confidences: List of confidences (max probability per sample).
            prob_dicts:  List of probability dicts per sample.
        """
        x = np.asarray(windows_tf)
        if x.ndim != 4:
            raise ValueError(
                f"Expected windows_tf shape (batch, F, T, C); got {x.shape}"
            )

        proba_all = self.model.predict(
            x,
            batch_size=self.config.batch_size or 32,
            verbose=0,
        )

        labels: List[str] = []
        confidences: List[float] = []
        prob_dicts: List[Dict[str, float]] = []

        for proba in proba_all:
            proba = np.asarray(proba)
            idx = int(np.argmax(proba))
            conf = float(proba[idx])

            if 0 <= idx < len(self.class_names):
                label = self.class_names[idx]
            else:
                label = str(idx)

            prob_dict: Dict[str, float] = {}
            for i, p in enumerate(proba):
                if 0 <= i < len(self.class_names):
                    name = self.class_names[i]
                else:
                    name = str(i)
                prob_dict[name] = float(p)

            labels.append(label)
            confidences.append(conf)
            prob_dicts.append(prob_dict)

        return labels, confidences, prob_dicts

