"""
emotion_to_action.py
=====================

Configurable mapping from emotion labels to **automation commands**.

This module is intentionally:
  - Independent of any specific hardware or IoT protocol.
  - Focused purely on symbolic commands, e.g.:
        "open_hand", "close_hand", "idle", "grip"
  - Reusable across Phase-1 (music / UI) and Phase-2 (automation / IoT).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional


@dataclass(frozen=True)
class AutomationCommand:
    """
    Symbolic automation command.

    Examples:
        AutomationCommand(name="open_hand", params={"speed": 0.8})
        AutomationCommand(name="idle", params={})
    """

    name: str
    params: Dict


class EmotionToActionMapper:
    """
    Maps emotion labels to symbolic automation commands.

    This layer does **not** know anything about:
      - Hardware (servos, motors, prosthetics)
      - Protocols (MQTT, HTTP, BLE, etc.)

    It only returns an `AutomationCommand` describing *what* should happen,
    not *how* it is executed.
    """

    def __init__(self, mapping: Dict[str, Dict]):
        """
        Args:
            mapping:
                Dictionary of emotion → command spec, e.g.:

                {
                  "positive": {"name": "open_hand", "params": {"speed": 0.8}},
                  "neutral":  {"name": "idle", "params": {}},
                  "negative": {"name": "close_hand", "params": {"speed": 0.6}},
                  "focus":    {"name": "grip", "params": {"force": 0.5}}
                }
        """
        self._mapping = mapping or {}

    def map_emotion(self, emotion: str) -> Optional[AutomationCommand]:
        """
        Map an emotion label to a symbolic automation command.

        Args:
            emotion: String emotion label (case-insensitive).

        Returns:
            AutomationCommand or None if no mapping exists.
        """
        if emotion is None:
            return None

        key = str(emotion).lower()
        spec = self._mapping.get(key)
        if not spec:
            return None

        name = spec.get("name")
        if not name:
            return None

        params = spec.get("params") or {}
        return AutomationCommand(name=name, params=dict(params))

