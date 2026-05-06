# 🔧 Motion Control Technical Reference

## Architecture Overview

```
┌─────────────────────────────────────────────────────────────┐
│         Streamlit Dashboard (UI Layer)                      │
│  - Control Panel Tab (Settings & Testing)                   │
│  - Live Monitor Tab (Real-time Emotion → Motion)            │
└────────────────┬────────────────────────────────────────────┘
                 │
                 ├──→ motion_config.py (Configuration Layer)
                 │    - Load/save settings from JSON
                 │    - Provide emotion-speed mapping
                 │
                 └──→ utils/arduino_hand.py (Communication Layer)
                      - ArduinoHandController class
                      - Command queue (thread-safe)
                      - Serial port management
                      │
                      └──→ Arduino (Firmware Layer)
                           - Servo control
                           - Speed-based actuation
                           - Position feedback
```

## Core Components

### 1. motion_config.py

**Purpose**: Manage hand motion configuration and settings persistence

**Key Functions:**

```python
def load_config() -> dict:
    """Load config from motion_config.json or return defaults"""
    # Returns dict with 'motion' and 'emotions' keys

def save_config(config: dict) -> bool:
    """Persist config to motion_config.json"""
    # Writes JSON, returns True on success

def get_emotion_speed(emotion: str, config: dict) -> int:
    """Get configured speed for emotion (1-10)"""
    # emotion: "positive", "negative", or "neutral"
    # Returns: speed value from config

def get_emotion_command(emotion: str) -> str:
    """Get command string for emotion"""
    # Returns: "OPEN", "CLOSE", or "RELAX"
```

**Configuration Structure:**

```json
{
  "motion": {
    "speed": 7,                    // Default speed (1-10)
    "intensity": 5,                // Close position in degrees
    "smoothness": 20,              // Number of steps
    "delay_between_commands": 0.5  // Time between commands (s)
  },
  "emotions": {
    "positive": {
      "command": "OPEN",
      "speed": 7
    },
    "negative": {
      "command": "CLOSE",
      "speed": 7
    },
    "neutral": {
      "command": "RELAX",
      "speed": 5
    }
  }
}
```

### 2. utils/arduino_hand.py

**Purpose**: Serial communication with Arduino, command queuing

**ArduinoHandController Class:**

```python
class ArduinoHandController:
    def __init__(self, port=None, baudrate=9600, timeout=1.0)
    
    # Core methods:
    def send_command(command: str) -> bool
    
    def send_command_with_speed(action: str, speed: int) -> bool
        # action: "OPEN" or "CLOSE"
        # speed: 1-10
    
    def move_to_position(angle: int) -> bool
        # angle: 0-180 degrees
    
    def set_speed(speed: int) -> bool
        # speed: 1-10
    
    def relax_hand() -> bool
    
    def get_status() -> str
        # Request Arduino status report
    
    def is_connected() -> bool
```

**Global Functions (API):**

```python
def initialize_controller(port=None) -> bool
    # Must call before using other functions

def send_command(command: str) -> bool
    # Send raw command string

def send_command_with_speed(action: str, speed: int) -> bool
    # OPEN or CLOSE with speed 1-10

def move_to_position(angle: int) -> bool
    # Move to specific angle (0-180)

def set_hand_speed(speed: int) -> bool
    # Set default speed

def relax_hand() -> bool
    # Move to neutral position (90°)

def send_emotion_command(emotion: str, speed: int) -> bool
    # emotion: "positive", "negative", "neutral"

def get_status() -> str
    # Request current servo positions
```

**Thread Safety:**

- Commands queued in background thread
- Enqueue operation O(1), non-blocking
- Dequeue in worker thread with debouncing
- Min 0.5s between duplicate commands
- Retry logic: 3 attempts for each command

### 3. Arduino Firmware (robotic_hand.ino)

**Protocol Specification:**

| Command | Format | Description | Response |
|---------|--------|-------------|----------|
| OPEN | `OPEN[:speed]` | Open hand | `HAND_OPENED` |
| CLOSE | `CLOSE[:speed]` | Close hand | `HAND_CLOSED` |
| RELAX | `RELAX` | Neutral position (90°) | `HAND_RELAXED` |
| POSITION | `POSITION:angle` | Move to angle (0-180) | `AT_POSITION:angle` |
| SPEED | `SPEED:value` | Set default speed (1-10) | `SPEED_SET:value` |
| STATUS | `STATUS` | Get servo positions | `SERVOS:p0,p1,p2,p3,p4` |

**Speed Mapping:**

```
Speed 1  → 50 steps, 5ms delay   = ~250ms total
Speed 2  → 45 steps, 7ms delay   = ~315ms total
Speed 3  → 40 steps, 8ms delay   = ~320ms total
...
Speed 9  → 15 steps, 25ms delay  = ~375ms total
Speed 10 → 10 steps, 30ms delay  = ~300ms total

Formula:
  steps = 60 - (5 * speed)
  delay_ms = 5 + (2.5 * speed)
```

**Servo Pin Assignment:**

```
Pin 3:  Thumb
Pin 5:  Index
Pin 6:  Middle
Pin 9:  Ring
Pin 10: Pinky
All driven by single position target (move together)
```

**Example Arduino Code Segment:**

```cpp
void moveToPositionWithSpeed(int targetPosition, int speed) {
  int steps = constrain(60 - (5 * speed), 10, 50);
  int delayMs = constrain(5 + (speed * 2.5), 5, 30);
  
  int currentPos = servos[0].read();
  int direction = (targetPosition > currentPos) ? 1 : -1;
  
  while (currentPos != targetPosition) {
    currentPos += direction;
    for (int i = 0; i < 5; i++) {
      servos[i].write(currentPos);
    }
    delay(delayMs);
  }
}
```

## Integration Points

### Streamlit Dashboard Integration

**Control Panel Tab:**

```python
import streamlit as st
from motion_config import load_config, save_config, get_emotion_speed
from utils.arduino_hand import *

# Initialize on first run
if 'motion_config' not in st.session_state:
    st.session_state.motion_config = load_config()
    initialize_controller()

# Speed control slider
speed = st.slider("Global Speed", 1, 10, 7)

# Test button
if st.button("Test OPEN"):
    send_command_with_speed("OPEN", speed)

# Save settings
if st.button("Save Motion Settings"):
    st.session_state.motion_config['motion']['speed'] = speed
    save_config(st.session_state.motion_config)
```

**Live Monitor Tab:**

```python
# In emotion detection loop
emotion_str = prediction  # "positive", "negative", "neutral"
emotion_speed = get_emotion_speed(emotion_str, config)
success = send_emotion_command(emotion_str, emotion_speed)

if success:
    st.success(f"Sent {emotion_str} command at speed {emotion_speed}")
else:
    st.error("Failed to send command")
```

## Extension Points

### 1. Custom Gesture Sequences

**Example: "Excited" Gesture**

```python
def excited_gesture(speed: int = 7):
    """Play excited gesture: rapid open-close"""
    send_command_with_speed("OPEN", speed)
    time.sleep(0.3)
    send_command_with_speed("CLOSE", speed)
    time.sleep(0.3)
    send_command_with_speed("OPEN", speed)
    return True

# In motion_config.json:
# "emotions": {
#   "excited": {"command": "SEQUENCE:excited", "speed": 8}
# }
```

### 2. Confidence-Based Intensity

```python
def send_emotion_with_confidence(emotion: str, confidence: float):
    """Adjust intensity based on prediction confidence"""
    # confidence: 0.0-1.0
    
    speed = int(5 + (confidence * 5))  # 5-10 based on confidence
    intensity = int(confidence * 100)  # 0-100%
    
    send_emotion_command(emotion, speed)
    return speed
```

### 3. Multi-Gesture Support

```python
# Extend motion_config.json:
"gestures": {
  "thumbs_up": {"positions": [0, 45, 90, 135, 180], "speed": 5},
  "wave": {"positions": [90, 80, 100, 80, 100, 90], "speed": 3},
  "fist_pump": {"positions": [180, 90, 180, 90, 180], "speed": 8}
}

def play_gesture(gesture_name: str):
    gesture = config['gestures'][gesture_name]
    speed = gesture['speed']
    for pos in gesture['positions']:
        move_to_position(pos, speed)
        time.sleep(0.2)
```

### 4. Recording & Playback

```python
def record_motion(duration: int = 5):
    """Record servo positions for duration (seconds)"""
    import time
    positions = []
    start = time.time()
    
    while time.time() - start < duration:
        status = get_status()  # Get current positions
        positions.append((time.time(), status))
        time.sleep(0.1)
    
    return positions

def playback_recording(recording: list, speed_factor: float = 1.0):
    """Playback recorded motion"""
    # Interpolate between recorded positions
    # Adjust timing by speed_factor
    pass
```

## Performance Considerations

**Command Queue Depth:** Max 100 pending commands (prevent memory leak)

**Serial Baud Rate:** 9600 baud (Arduino limitation)
- Command size: ~20 bytes typical
- Transmission time: ~20ms
- Effective command rate: ~50 commands/second

**Update Frequency:** 
- Dashboard UI: 10Hz (100ms refresh)
- Emotion detection: 5Hz typical (200ms)
- Arduino servo update: 50Hz (Arduino hardware)

**Debounce Strategy:**
- Same command: minimum 500ms between sends
- Different command: immediate queue
- Rationale: Prevent redundant servo movements

## Debugging

**Enable Verbose Logging:**

```python
import logging
logging.basicConfig(level=logging.DEBUG)
logger = logging.getLogger('arduino_hand')
# Now get detailed debug output
```

**Test Arduino Communication:**

```bash
python manage_arduino.py --test
# Opens serial port and sends test commands
```

**Validate Configuration:**

```python
from motion_config import load_config
config = load_config()
print(config)  # Verify structure
```

**Simulate Commands (without Arduino):**

```python
# In motion_config.py, add mock mode
MOCK_MODE = True  # Set to True to simulate without hardware
```

## Versioning & Compatibility

**Arduino Firmware Version:** 2.0 (Speed-enabled)
- Required: Arduino UNO or compatible
- Library: Servo.h (built-in)
- Compatibility: Python 3.7+, Streamlit 1.0+

**Protocol Backward Compatibility:**
- `OPEN` still works (uses default speed)
- `CLOSE` still works (uses default speed)
- New commands: `OPEN:5`, `POSITION:90`, etc.

## Testing Checklist

- [ ] Arduino connects on startup
- [ ] `OPEN` command opens all servos
- [ ] `CLOSE` command closes all servos
- [ ] `RELAX` moves to 90° position
- [ ] `POSITION:X` moves to X degrees
- [ ] Speed parameter changes actuation timing
- [ ] Debouncing prevents rapid spam
- [ ] Configuration persists to JSON
- [ ] Dashboard controls update behavior
- [ ] Emotion detection sends correct commands