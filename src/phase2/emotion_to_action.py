from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional


@dataclass(frozen=True)
class ActionCommand:
    """
    Symbolic command for IoT device control (mechanical hand).

    This is intentionally *not* direct prosthetic control.
    """

    command: str
    payload: Dict


class EmotionToActionMapper:
    """
    Maps predicted emotion -> symbolic device command.
    """

    def __init__(self, mapping: Dict[str, Dict]):
        """
        mapping example:
          {
            "positive": {"command": "HAND_OPEN", "payload": {"speed": 0.7}},
            "neutral":  {"command": "HAND_STOP", "payload": {}},
            "negative": {"command": "HAND_CLOSE", "payload": {"speed": 0.5}}
          }
        """
        self.mapping = mapping or {}

    def map(self, emotion: str) -> Optional[ActionCommand]:
        key = (emotion or "").lower()
        entry = self.mapping.get(key)
        if not entry:
            return None
        cmd = entry.get("command")
        if not cmd:
            return None
        payload = entry.get("payload") or {}
        return ActionCommand(command=str(cmd), payload=dict(payload))

