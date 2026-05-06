from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np

from .deep_model import Phase2DeepEmotionModel
from .emotion_to_action import EmotionToActionMapper
from .iot_client import IoTCommandClient
from .time_frequency import TimeFreqSpec, window_to_tf_tensor
from .windowing import WindowSpec, window_raw_eeg


@dataclass(frozen=True)
class Phase2Prediction:
    emotion: str
    confidence: float
    probabilities: Dict[str, float]
    iot_sent: bool
    iot_result: Optional[Dict]


class Phase2EmotionAutomationPipeline:
    """
    Phase-2 end-to-end:
      raw EEG -> windowing -> time-frequency -> deep model -> emotion -> command -> IoT send
    """

    def __init__(
        self,
        *,
        model: Phase2DeepEmotionModel,
        class_names: List[str],
        window_spec: WindowSpec,
        tf_spec: TimeFreqSpec,
        action_mapper: EmotionToActionMapper,
        iot_client: Optional[IoTCommandClient] = None,
        send_iot: bool = True,
    ):
        self.model = model
        self.class_names = list(class_names)
        self.window_spec = window_spec
        self.tf_spec = tf_spec
        self.action_mapper = action_mapper
        self.iot_client = iot_client
        self.send_iot = send_iot

    def predict_from_raw(
        self,
        eeg: np.ndarray,
        *,
        use_center_window: bool = True,
    ) -> Phase2Prediction:
        """
        Args:
            eeg: (n_channels, n_times) or (n_times,)
        """
        windows, _ = window_raw_eeg(eeg, self.window_spec, drop_last_incomplete=True)
        if windows.shape[0] == 0:
            raise ValueError("No windows could be extracted from EEG input")

        if use_center_window:
            win = windows[windows.shape[0] // 2]
            batch = win[None, ...]  # (1, C, T)
        else:
            batch = windows  # (W, C, T)

        # Convert each window -> TF tensor -> model input
        tf_tensors = np.stack([window_to_tf_tensor(w, self.tf_spec) for w in batch], axis=0)
        # proba: (batch, n_classes)
        proba = self.model.predict_proba(tf_tensors)
        # Aggregate if multiple windows
        proba_mean = np.mean(proba, axis=0)
        idx = int(np.argmax(proba_mean))
        emotion = self.class_names[idx]
        confidence = float(proba_mean[idx])
        prob_dict = {name: float(proba_mean[i]) for i, name in enumerate(self.class_names)}

        iot_result = None
        iot_sent = False
        if self.send_iot and self.iot_client is not None:
            action = self.action_mapper.map(emotion)
            if action is not None:
                iot_result = self.iot_client.send(action.command, action.payload)
                iot_sent = bool(iot_result.get("ok"))

        return Phase2Prediction(
            emotion=emotion,
            confidence=confidence,
            probabilities=prob_dict,
            iot_sent=iot_sent,
            iot_result=iot_result,
        )

