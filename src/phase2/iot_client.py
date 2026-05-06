from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional


@dataclass(frozen=True)
class IoTClientConfig:
    """
    HTTP-based IoT control configuration.
    """

    base_url: str
    command_path: str = "/command"
    timeout_seconds: float = 2.0
    enabled: bool = True


class IoTCommandClient:
    """
    Sends symbolic commands to an IoT device (e.g., ESP32 controlling a mechanical hand).

    Transport: HTTP POST JSON (simple, common in IoT gateways).
    """

    def __init__(self, cfg: IoTClientConfig):
        self.cfg = cfg

    def send(self, command: str, payload: Optional[Dict] = None) -> Dict:
        """
        Returns:
            dict with keys:
              - ok: bool
              - status_code: int|None
              - response: str|None
              - error: str|None
        """
        if not self.cfg.enabled:
            return {"ok": True, "status_code": None, "response": "disabled", "error": None}

        payload = payload or {}
        body = {"command": command, "payload": payload}

        try:
            import requests
        except Exception as e:  # pragma: no cover
            return {"ok": False, "status_code": None, "response": None, "error": f"requests_not_installed: {e}"}

        url = self.cfg.base_url.rstrip("/") + "/" + self.cfg.command_path.lstrip("/")
        try:
            r = requests.post(url, json=body, timeout=self.cfg.timeout_seconds)
            return {
                "ok": bool(200 <= r.status_code < 300),
                "status_code": r.status_code,
                "response": r.text,
                "error": None if (200 <= r.status_code < 300) else f"http_{r.status_code}",
            }
        except Exception as e:
            return {"ok": False, "status_code": None, "response": None, "error": str(e)}

