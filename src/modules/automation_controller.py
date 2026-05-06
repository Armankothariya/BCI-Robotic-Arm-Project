"""
automation_controller.py
=========================

High-level automation bridge:

    emotion_label
      → EmotionToActionMapper (symbolic AutomationCommand)
      → IoTClient.send_command(...)

This module contains **no** evaluation or ML logic; it simply connects
predicted emotion labels to device/IoT commands when automation is enabled.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional

import logging
import time

from .emotion_to_action import AutomationCommand, EmotionToActionMapper
from .iot_client import IoTClient, IoTClientConfig
from ..runtime.runtime_state import (
    get_state,
    update_emotion,
    update_command,
    set_automation_enabled,
    append_log,
    update_iot_result,
    append_transition,
)


logger = logging.getLogger(__name__)


@dataclass
class AutomationConfig:
    """
    Configuration for the AutomationController.

    Attributes:
        enabled:
            Whether automation should be active.
        emotion_mapping:
            Dict used to build EmotionToActionMapper. Example:
              {
                "positive": {"name": "open_hand", "params": {"speed": 0.8}},
                "neutral":  {"name": "idle", "params": {}},
                "negative": {"name": "close_hand", "params": {"speed": 0.5}},
              }
        iot_config:
            IoTClientConfig for HTTP/MQTT transport.
    """

    enabled: bool = True
    emotion_mapping: Optional[Dict[str, Dict]] = None
    iot_config: Optional[IoTClientConfig] = None
    command_cooldown_seconds: float = 0.75
    deduplicate_commands: bool = True


class AutomationController:
    """
    Bridge between emotion predictions and device automation.

    Public API:
        - AutomationController(enabled: bool = True, ...)
        - handle_emotion(emotion_label: str)
    """

    def __init__(self, enabled: bool = True,
                 emotion_mapping: Optional[Dict[str, Dict]] = None,
                 iot_config: Optional[IoTClientConfig] = None,
                 command_cooldown_seconds: float = 0.75,
                 deduplicate_commands: bool = True):
        """
        Initialize the controller.

        Args:
            enabled:
                If False, `handle_emotion` will only log and not send commands.
            emotion_mapping:
                Mapping passed to EmotionToActionMapper.
            iot_config:
                IoTClientConfig instance for HTTP/MQTT communication.
        """
        self.enabled = enabled
        self.command_cooldown_seconds = max(0.0, float(command_cooldown_seconds))
        self.deduplicate_commands = bool(deduplicate_commands)
        self._last_sent_command: Optional[str] = None
        self._last_sent_at: float = 0.0

        # Build mapper
        mapping = emotion_mapping or {}
        self._mapper = EmotionToActionMapper(mapping)

        # Build IoT client if config provided
        self._iot_client: Optional[IoTClient] = None
        if iot_config is not None:
            self._iot_client = IoTClient(iot_config)

        # Initialize automation_enabled flag in shared runtime state
        set_automation_enabled(self.enabled)

        logger.info(
            f"AutomationController initialized (enabled={self.enabled}, "
            f"has_iot_client={self._iot_client is not None})"
        )

    def handle_emotion(
        self,
        emotion_label: str,
        confidence: Optional[float] = None,
        inference_time_ms: Optional[float] = None,
    ) -> None:
        """
        Handle a new emotion prediction.

        Flow:
            emotion_label
              → get_action() via EmotionToActionMapper
              → send_command() via IoTClient (if enabled and available)

        If automation is disabled, only logs and returns.

        Args:
            emotion_label: Predicted class label.
            confidence: Optional probability score (0–1) for threshold gating.
            inference_time_ms: Optional timing for monitoring logs.
        """
        if not emotion_label:
            logger.warning("[AutomationController] Empty emotion label; ignoring.")
            return

        state = get_state()
        prev_emotion: Optional[str] = state.get("last_emotion")

        # emotion_label → AutomationCommand
        cmd: Optional[AutomationCommand] = self._mapper.map_emotion(emotion_label)
        cmd_name = cmd.name if cmd is not None else None

        # Update shared runtime state regardless of whether we actually send
        update_emotion(emotion_label)
        update_command(cmd_name)
        append_log(
            emotion_label,
            cmd_name,
            log_type="emotion",
            confidence=confidence,
            inference_time_ms=inference_time_ms,
        )
        append_transition(prev_emotion, emotion_label, cmd_name)

        # Respect global automation toggle from runtime_state and local flag
        state = get_state()
        if not state.get("automation_enabled", False) or not self.enabled:
            append_log(
                emotion_label,
                cmd_name,
                log_type="system",
                event="automation_disabled",
            )
            logger.info(
                f"[AutomationController] Automation disabled. "
                f"Emotion='{emotion_label}', command={cmd_name} will not be sent."
            )
            return

        if self._iot_client is None:
            append_log(
                emotion_label,
                cmd_name,
                log_type="system",
                event="iot_client_not_configured",
            )
            logger.warning(
                "[AutomationController] IoT client not configured; "
                "no command will be sent."
            )
            return

        if cmd is None:
            append_log(
                emotion_label,
                None,
                log_type="system",
                event="no_mapping_for_emotion",
            )
            logger.info(
                f"[AutomationController] No automation mapping for emotion "
                f"'{emotion_label}'."
            )
            return

        threshold = float(state.get("confidence_threshold") or 0.0)
        if confidence is not None and confidence < threshold:
            append_log(
                emotion_label,
                cmd.name,
                log_type="system",
                event="skipped_below_confidence_threshold",
                confidence=confidence,
            )
            logger.info(
                f"[AutomationController] Skipping IoT: confidence={confidence:.3f} "
                f"< threshold={threshold:.3f}"
            )
            return

        delay_s = float(state.get("command_delay_seconds") or 0.0)
        if delay_s > 0:
            time.sleep(min(delay_s, 2.0))

        now = time.time()
        if (
            self.deduplicate_commands
            and cmd.name == self._last_sent_command
            and (now - self._last_sent_at) < self.command_cooldown_seconds
        ):
            append_log(
                emotion_label,
                cmd.name,
                log_type="system",
                event="command_throttled",
            )
            return

        # AutomationCommand → IoT send
        result = self._iot_client.send_command(cmd.name, cmd.params)
        update_iot_result(result)
        append_log(
            emotion_label,
            cmd.name,
            log_type="iot",
            event="iot_command_sent" if result.get("ok", False) else "iot_send_failed",
            iot_result=result,
        )
        if not result.get("ok", False):
            logger.warning(
                f"[AutomationController] IoT send failed for command={cmd.name}: "
                f"{result.get('error')}"
            )
        else:
            self._last_sent_command = cmd.name
            self._last_sent_at = now
            logger.info(
                f"[AutomationController] Sent command={cmd.name} "
                f"for emotion='{emotion_label}'."
            )

