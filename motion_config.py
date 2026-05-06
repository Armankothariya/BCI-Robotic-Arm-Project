#!/usr/bin/env python3
"""
Enhanced Emotion-to-Motion Configuration
Settings for hand control responsiveness and behavior
"""

import json
from pathlib import Path
from typing import Dict, Any

PROJECT_ROOT = Path(__file__).resolve().parent
CONFIG_FILE = PROJECT_ROOT / "motion_config.json"

DEFAULT_CONFIG = {
    "motion": {
        "speed": 7,  # 1-10, default 7
        "intensity": 5,  # 1-10, how much to close (5 = half close, 10 = full close)
        "smoothness": 20,  # 1-100, higher = more steps = smoother
        "delay_between_commands": 0.5,  # seconds to wait between commands
    },
    "emotions": {
        "positive": {
            "command": "OPEN",
            "speed": 7,
            "intensity": None,  # Use motion.intensity
            "description": "Hand opens when happy/positive"
        },
        "negative": {
            "command": "CLOSE",
            "speed": 7,
            "intensity": None,
            "description": "Hand closes when sad/negative"
        },
        "neutral": {
            "command": "RELAX",
            "speed": 5,
            "intensity": None,
            "description": "Hand relaxes (halfway) when neutral"
        }
    },
    "testing": {
        "enabled": False,
        "test_emotion": "positive",
        "test_speed": 7,
        "test_position": 45,  # degrees
    },
    "debouncing": {
        "enabled": True,
        "min_emotion_change_threshold": 0.1,  # 10% confidence difference
        "same_emotion_cooldown": 1.0,  # seconds
    }
}

def load_config() -> Dict[str, Any]:
    """Load motion configuration from file or return defaults."""
    if CONFIG_FILE.exists():
        try:
            return json.loads(CONFIG_FILE.read_text())
        except Exception as e:
            print(f"Failed to load config: {e}, using defaults")
    return DEFAULT_CONFIG.copy()

def save_config(config: Dict[str, Any]) -> bool:
    """Save motion configuration to file."""
    try:
        CONFIG_FILE.write_text(json.dumps(config, indent=2))
        return True
    except Exception as e:
        print(f"Failed to save config: {e}")
        return False

def get_emotion_speed(emotion: str, config: Dict[str, Any]) -> int:
    """Get speed for a specific emotion."""
    emotion_config = config.get("emotions", {}).get(emotion.lower(), {})
    speed = emotion_config.get("speed")
    return speed if speed is not None else config.get("motion", {}).get("speed", 7)

def get_emotion_command(emotion: str, config: Dict[str, Any]) -> str:
    """Get command for a specific emotion."""
    emotion_config = config.get("emotions", {}).get(emotion.lower(), {})
    return emotion_config.get("command", "RELAX")