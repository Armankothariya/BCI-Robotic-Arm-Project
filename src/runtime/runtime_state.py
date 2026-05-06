"""
runtime_state.py
================

Shared in-memory runtime state for Phase-2 demos.

This module is intentionally dependency-free and can be safely imported
from both the pipeline and the Streamlit dashboard.
"""

from __future__ import annotations

from datetime import datetime
import os
from pathlib import Path
from typing import Any, Dict, Optional
import json


# Shared JSON file located at project root so that multiple
# processes (pipeline + Streamlit dashboard) can share state.
PROJECT_ROOT = Path(__file__).resolve().parents[2]
STATE_FILE = PROJECT_ROOT / "runtime_state.json"


def _now() -> str:
    return datetime.now().isoformat()


def _default_state() -> Dict[str, Any]:
    return {
        "pipeline_running": False,
        "last_emotion": None,
        "last_command": None,
        "automation_enabled": False,
        "iot_last_result": None,
        "last_update_time": None,
        "log": [],
        # Phase-2 live monitoring / dashboard (extended)
        "confidence": None,
        "last_inference_time_ms": None,
        "feature_snapshot": None,
        "eeg_snapshot": None,
        "samples_processed": 0,
        "avg_latency_ms": None,
        "fps_estimate": None,
        "recent_inference_ms": [],
        "confidence_threshold": 0.0,
        "command_delay_seconds": 0.0,
        "transition_log": [],
        "top_feature_contributions": [],
        "last_prediction_detail": None,
    }


def _load_state() -> Dict[str, Any]:
    if not STATE_FILE.exists():
        state = _default_state()
        _save_state(state)
        return state
    try:
        with STATE_FILE.open("r", encoding="utf-8") as f:
            data = json.load(f)
    except Exception:
        data = _default_state()
        _save_state(data)
        return data

    # Ensure all required keys exist (forward-compatible merge)
    default = _default_state()
    for k, v in default.items():
        if k not in data:
            data[k] = v
    return data


def _save_state(state: Dict[str, Any]) -> None:
    """Atomically write JSON to STATE_FILE (write-then-rename)."""
    tmp_path = STATE_FILE.with_suffix(".tmp")
    try:
        with tmp_path.open("w", encoding="utf-8") as f:
            json.dump(state, f, indent=2)
        # os.replace is atomic on Windows & POSIX
        os.replace(tmp_path, STATE_FILE)
    except Exception:
        # Best-effort cleanup
        try:
            if tmp_path.exists():
                tmp_path.unlink(missing_ok=True)  # type: ignore[arg-type]
        except Exception:
            pass
    try:
        with STATE_FILE.open("w", encoding="utf-8") as f:
            json.dump(state, f, indent=2)
    except Exception:
        # Fail silently; monitoring is best-effort
        pass


def load_state() -> Dict[str, Any]:
    """Public helper to fetch current shared state from disk."""
    return _load_state()


def get_state() -> Dict[str, Any]:  # backward compatibility
    """Return the current runtime state from the JSON backend."""
    return _load_state()


def set_running(flag: bool) -> None:
    state = _load_state()
    state["pipeline_running"] = bool(flag)
    state["last_update_time"] = _now()
    _save_state(state)


def update_emotion(emotion: Optional[str]) -> None:
    state = _load_state()
    state["last_emotion"] = emotion
    state["last_update_time"] = _now()
    _save_state(state)


def update_command(command: Optional[str]) -> None:
    state = _load_state()
    state["last_command"] = command
    state["last_update_time"] = _now()
    _save_state(state)


def set_automation_enabled(flag: bool) -> None:
    state = _load_state()
    state["automation_enabled"] = bool(flag)
    state["last_update_time"] = _now()
    _save_state(state)


def update_iot_result(result: Optional[Dict[str, Any]]) -> None:
    state = _load_state()
    state["iot_last_result"] = result
    state["last_update_time"] = _now()
    _save_state(state)


def append_log(
    emotion: Optional[str],
    command: Optional[str],
    log_type: str = "emotion",
    event: Optional[str] = None,
    iot_result: Optional[Dict[str, Any]] = None,
    confidence: Optional[float] = None,
    inference_time_ms: Optional[float] = None,
) -> None:
    state = _load_state()
    now = _now()
    entry = {
        "timestamp": now,
        "time": now,  # backward compatibility for older readers
        "type": log_type,
        "emotion": emotion,
        "command": command,
    }
    if event:
        entry["event"] = event
    if iot_result is not None:
        entry["iot_result"] = iot_result
    if confidence is not None:
        entry["confidence"] = confidence
    if inference_time_ms is not None:
        entry["inference_time_ms"] = inference_time_ms

    state["log"].append(entry)
    state["last_update_time"] = now
    # Keep runtime file bounded in long-running sessions.
    if len(state["log"]) > 1000:
        state["log"] = state["log"][-1000:]

    _save_state(state)


def patch_state(updates: Dict[str, Any]) -> None:
    """Merge updates into runtime state (for dashboard controls)."""
    state = _load_state()
    for k, v in updates.items():
        state[k] = v
    state["last_update_time"] = _now()
    _save_state(state)


def reset_phase2_session_counters() -> None:
    """Clear rolling counters at the start of a Phase-2 streaming demo."""
    state = _load_state()
    state["samples_processed"] = 0
    state["recent_inference_ms"] = []
    state["avg_latency_ms"] = None
    state["fps_estimate"] = None
    state["transition_log"] = []
    state["last_update_time"] = _now()
    _save_state(state)


def append_transition(
    from_emotion: Optional[str],
    to_emotion: Optional[str],
    command: Optional[str],
) -> None:
    """Record a state transition for dashboard visualization (bounded list)."""
    state = _load_state()
    tl = state.get("transition_log") or []
    line = f"{from_emotion or '—'} → {to_emotion or '—'} → {command or '—'}"
    tl.append(
        {
            "timestamp": _now(),
            "from": from_emotion,
            "to": to_emotion,
            "command": command,
            "line": line,
        }
    )
    state["transition_log"] = tl[-20:]
    state["last_update_time"] = _now()
    _save_state(state)


def apply_phase2_frame(
    *,
    emotion: str,
    confidence: float,
    inference_time_ms: float,
    feature_snapshot: Any,
    eeg_snapshot: Any,
    top_features: Any,
    mapped_command_preview: Optional[str] = None,
    write_emotion: bool = True,
) -> None:
    """
    Persist one Phase-2 inference frame for the Streamlit monitoring layer.
    Does not send IoT; AutomationController handles that separately.

    If write_emotion is False, skip updating last_emotion so callers can let
    AutomationController.update_emotion run first (preserves transition prev).
    """
    state = _load_state()
    if write_emotion:
        state["last_emotion"] = emotion
    state["confidence"] = float(confidence)
    state["last_inference_time_ms"] = float(inference_time_ms)
    state["feature_snapshot"] = feature_snapshot
    state["eeg_snapshot"] = eeg_snapshot
    state["top_feature_contributions"] = top_features
    state["last_prediction_detail"] = {
        "emotion": emotion,
        "confidence": float(confidence),
        "inference_time_ms": float(inference_time_ms),
        "top_features": top_features,
        "mapped_command_preview": mapped_command_preview,
    }

    n = int(state.get("samples_processed") or 0) + 1
    state["samples_processed"] = n
    recent = list(state.get("recent_inference_ms") or [])
    recent.append(float(inference_time_ms))
    recent = recent[-50:]
    state["recent_inference_ms"] = recent
    if recent:
        avg = float(sum(recent) / len(recent))
        state["avg_latency_ms"] = avg
        state["fps_estimate"] = (1000.0 / avg) if avg > 0 else None

    state["last_update_time"] = _now()
    _save_state(state)

