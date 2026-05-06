"""
Phase-2 runner: time-series + time-frequency + deep learning + IoT automation.

This is intentionally separate from `src/pipeline/run_pipeline.py` (Phase-1 baseline + EEGNet research path)
to avoid breaking or refactoring existing behavior.
"""

from __future__ import annotations

import os
import sys
import logging
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

# Add the project root to the Python path (matches Phase-1 runner behavior)
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

from src.modules.config_loader import load_config
from src.modules.data_loader import DatasetLoader
from src.phase2.deep_model import DeepModelSpec, Phase2DeepEmotionModel, build_tf_cnn
from src.phase2.emotion_to_action import EmotionToActionMapper
from src.phase2.iot_client import IoTClientConfig, IoTCommandClient
from src.phase2.predictor import Phase2EmotionAutomationPipeline
from src.phase2.time_frequency import TimeFreqSpec
from src.phase2.windowing import WindowSpec


logger = logging.getLogger(__name__)


def _setup_logging():
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(levelname)s - %(message)s",
        handlers=[logging.StreamHandler()],
    )


def _load_raw_dataset(config: Dict[str, Any]) -> Dict[str, Any]:
    dataset_key = config.get("use_dataset", "kaggle_temp")
    ds_cfg = config.get("datasets", {}).get(dataset_key, {})
    if ds_cfg.get("format") != "raw":
        raise ValueError(
            f"Phase-2 requires a raw EEG dataset (datasets.{dataset_key}.format: raw). Got: {ds_cfg.get('format')}"
        )

    loader = DatasetLoader()
    loader.config = config
    X, y, label_encoder = loader.load_dataset()
    class_names: List[str] = label_encoder.classes_.tolist() if label_encoder is not None else sorted(set(y.tolist()))
    fs = float(ds_cfg.get("sampling_rate", 128))

    # Ensure (n_samples, n_channels, n_times)
    if X.ndim == 2:
        X = X.reshape(X.shape[0], 1, X.shape[1])
    if X.ndim != 3:
        raise ValueError(f"Expected raw X to be 3D (n_samples,n_channels,n_times). Got: {X.shape}")

    return {"X": X, "y": y, "class_names": class_names, "sampling_rate": fs}


def main():
    _setup_logging()
    config_path = "config.yaml"
    config = load_config(config_path)

    phase2_cfg = config.get("phase2", {})
    if not phase2_cfg.get("enabled", False):
        logger.error("Phase-2 is disabled. Set `phase2.enabled: true` in config.yaml")
        return

    data = _load_raw_dataset(config)
    X: np.ndarray = data["X"]
    class_names: List[str] = data["class_names"]
    fs: float = data["sampling_rate"]

    # Specs
    w_cfg = phase2_cfg.get("windowing", {})
    window_spec = WindowSpec(
        window_seconds=float(w_cfg.get("window_seconds", 2.0)),
        step_seconds=float(w_cfg.get("step_seconds", 0.5)),
        sampling_rate_hz=fs,
    )

    tf_cfg = phase2_cfg.get("time_frequency", {})
    tf_spec = TimeFreqSpec(
        method="stft",
        sampling_rate_hz=fs,
        nperseg=int(tf_cfg.get("nperseg", int(fs))),
        noverlap=int(tf_cfg.get("noverlap", int(0.75 * float(tf_cfg.get("nperseg", int(fs)))))),
        nfft=int(tf_cfg.get("nfft", 256)),
        log_power=bool(tf_cfg.get("log_power", True)),
    )

    # Infer TF input shape from one window of one sample
    sample = X[0]
    from src.phase2.time_frequency import window_to_tf_tensor

    tf_tensor = window_to_tf_tensor(sample[:, : window_spec.window_size()], tf_spec)
    F, T, C = tf_tensor.shape

    # Build or load model
    model_cfg = phase2_cfg.get("model", {})
    if model_cfg.get("load_path"):
        import tensorflow as tf

        model = tf.keras.models.load_model(model_cfg["load_path"])
    else:
        cnn = build_tf_cnn(
            DeepModelSpec(
                class_names=class_names,
                input_freq_bins=F,
                input_time_frames=T,
                input_channels=C,
                learning_rate=float(model_cfg.get("learning_rate", 1e-3)),
            )
        )
        model = cnn

    deep_model = Phase2DeepEmotionModel(model=model, class_names=class_names)

    # Action mapping + IoT
    mapper = EmotionToActionMapper(phase2_cfg.get("emotion_to_command", {}) or {})
    iot_cfg = phase2_cfg.get("iot", {}) or {}
    iot_client = IoTCommandClient(
        IoTClientConfig(
            base_url=str(iot_cfg.get("base_url", "http://127.0.0.1:8080")),
            command_path=str(iot_cfg.get("command_path", "/command")),
            timeout_seconds=float(iot_cfg.get("timeout_seconds", 2.0)),
            enabled=bool(iot_cfg.get("enabled", False)),
        )
    )

    pipeline = Phase2EmotionAutomationPipeline(
        model=deep_model,
        class_names=class_names,
        window_spec=window_spec,
        tf_spec=tf_spec,
        action_mapper=mapper,
        iot_client=iot_client,
        send_iot=bool(iot_cfg.get("enabled", False)),
    )

    # Demo inference on first sample (extend later to streaming mode)
    pred = pipeline.predict_from_raw(X[0], use_center_window=True)
    logger.info(f"Phase-2 prediction: {pred.emotion} (conf={pred.confidence:.3f})")
    if pred.iot_result is not None:
        logger.info(f"IoT result: {pred.iot_result}")


if __name__ == "__main__":
    main()

