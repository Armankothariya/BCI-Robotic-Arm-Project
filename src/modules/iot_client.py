"""
iot_client.py
==============

Communication client for sending **automation commands** to an ESP32-based
controller using HTTP or MQTT.

This module is:
  - Independent of any machine learning or model logic.
  - Focused purely on transport (HTTP / MQTT) and error handling.

Typical usage:
  - Build a high-level `AutomationCommand` in another module
    (e.g., from `emotion_to_action.EmotionToActionMapper`).
  - Pass that command here to be delivered to the ESP32 controller.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional, Literal

import json
import logging


logger = logging.getLogger(__name__)

TransportMode = Literal["http", "mqtt"]


@dataclass
class IoTClientConfig:
    """
    Configuration for communication with an ESP32 controller.

    Attributes:
        mode:
            "http" or "mqtt".
        base_url:
            Base URL for HTTP mode, e.g. "http://192.168.1.50:8080".
        http_path:
            Path for command endpoint, e.g. "/command".
        mqtt_broker:
            MQTT broker host (e.g. "192.168.1.50").
        mqtt_port:
            MQTT broker port (e.g. 1883).
        mqtt_topic:
            MQTT topic for commands, e.g. "bci/hand/command".
        timeout_seconds:
            HTTP timeout in seconds.
    """

    mode: TransportMode = "http"

    # HTTP
    base_url: str = "http://127.0.0.1:8080"
    http_path: str = "/command"
    timeout_seconds: float = 2.0

    # MQTT
    mqtt_broker: str = "127.0.0.1"
    mqtt_port: int = 1883
    mqtt_topic: str = "bci/hand/command"


class IoTClient:
    """
    High-level IoT client that hides HTTP vs MQTT details.

    It sends **symbolic automation commands** encoded as JSON:

        {
          "command": "<name>",
          "params": {...}
        }
    """

    def __init__(self, config: IoTClientConfig):
        self.config = config
        self._mqtt_client = None

        if self.config.mode == "mqtt":
            self._setup_mqtt()

    # ------------------------------------------------------------------ #
    # Public API
    # ------------------------------------------------------------------ #

    def send_command(self, command: str, params: Optional[Dict] = None) -> Dict:
        """
        Send a single automation command to the ESP32.

        Args:
            command:
                Symbolic command name, e.g. "open_hand", "close_hand", "idle".
            params:
                Optional dictionary of parameters (speed, force, etc.).

        Returns:
            result dict with keys:
              - ok: bool
              - transport: "http" or "mqtt"
              - status_code: int | None  (for HTTP)
              - error: str | None
        """
        payload = {
            "command": command,
            "params": params or {},
        }

        if self.config.mode == "http":
            return self._send_http(payload)
        elif self.config.mode == "mqtt":
            return self._send_mqtt(payload)
        else:
            return {
                "ok": False,
                "transport": self.config.mode,
                "status_code": None,
                "error": f"Unsupported transport mode: {self.config.mode}",
            }

    # ------------------------------------------------------------------ #
    # HTTP
    # ------------------------------------------------------------------ #

    def _send_http(self, payload: Dict) -> Dict:
        try:
            import requests
        except Exception as e:  # pragma: no cover - optional dependency
            logger.error(f"HTTP client error (requests not available): {e}")
            return {
                "ok": False,
                "transport": "http",
                "status_code": None,
                "error": f"requests_not_installed: {e}",
            }

        url = self.config.base_url.rstrip("/") + "/" + self.config.http_path.lstrip("/")
        try:
            resp = requests.post(
                url,
                json=payload,
                timeout=self.config.timeout_seconds,
            )
            ok = 200 <= resp.status_code < 300
            if not ok:
                logger.warning(
                    f"HTTP command failed: status={resp.status_code}, body={resp.text}"
                )

            return {
                "ok": ok,
                "transport": "http",
                "status_code": resp.status_code,
                "error": None if ok else f"http_{resp.status_code}",
            }
        except Exception as e:
            logger.error(f"HTTP command exception: {e}")
            return {
                "ok": False,
                "transport": "http",
                "status_code": None,
                "error": str(e),
            }

    # ------------------------------------------------------------------ #
    # MQTT
    # ------------------------------------------------------------------ #

    def _setup_mqtt(self) -> None:
        """
        Lazy-setup of MQTT client. This keeps failure localized and
        allows HTTP-only deployments without paho-mqtt installed.
        """
        try:
            import paho.mqtt.client as mqtt
        except Exception as e:  # pragma: no cover - optional dependency
            logger.error(f"MQTT client error (paho-mqtt not available): {e}")
            self._mqtt_client = None
            return

        client = mqtt.Client()
        try:
            client.connect(self.config.mqtt_broker, self.config.mqtt_port, keepalive=60)
            client.loop_start()
            self._mqtt_client = client
            logger.info(
                f"Connected to MQTT broker at {self.config.mqtt_broker}:{self.config.mqtt_port}"
            )
        except Exception as e:
            logger.error(f"Failed to connect to MQTT broker: {e}")
            self._mqtt_client = None

    def _send_mqtt(self, payload: Dict) -> Dict:
        if self._mqtt_client is None:
            # Try one more time to set up MQTT
            self._setup_mqtt()
            if self._mqtt_client is None:
                return {
                    "ok": False,
                    "transport": "mqtt",
                    "status_code": None,
                    "error": "mqtt_not_available_or_connection_failed",
                }

        try:
            data = json.dumps(payload)
            result = self._mqtt_client.publish(self.config.mqtt_topic, data, qos=1)
            # paho-mqtt returns (result, mid)
            status = getattr(result, "rc", result[0] if isinstance(result, tuple) else 0)
            ok = status == 0
            if not ok:
                logger.warning(f"MQTT publish failed: rc={status}")
            return {
                "ok": ok,
                "transport": "mqtt",
                "status_code": status,
                "error": None if ok else f"mqtt_rc_{status}",
            }
        except Exception as e:
            logger.error(f"MQTT command exception: {e}")
            return {
                "ok": False,
                "transport": "mqtt",
                "status_code": None,
                "error": str(e),
            }

