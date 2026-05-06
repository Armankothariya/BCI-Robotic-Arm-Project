# 🤖 Enhanced Arduino Robotic Hand Control

## Overview
The BCI system now includes advanced motion control features that allow you to customize how the robotic hand responds to emotions detected from EEG signals.

## Features Added

### 1. **Speed Control (1-10)**
- **Global Speed**: Sets default movement speed for all gestures
- **Emotion-Specific Speed**: Different speeds for positive/negative emotions
- Speed mapping:
  - 1-3: Slow, deliberate movements (good for presentation)
  - 4-6: Moderate speed (balanced)
  - 7-9: Fast, responsive (default for real-time feel)
  - 10: Maximum speed (fastest possible)

### 2. **Gesture Positions**
- **OPEN** (0°): Hand fully extended/relaxed
- **RELAX** (90°): Hand in neutral, relaxed position
- **CLOSE** (180°): Hand fully closed/clenched

### 3. **Custom Position Control**
- Move hand to any angle from 0-180 degrees
- Useful for testing specific positions
- Can create custom emotion mappings

### 4. **Motion Testing Tab** (in Control Panel)
Test gestures in real-time without triggering emotion detection:

**Preset Gestures:**
- Click "Test Gesture" buttons to move hand to predefined positions
- Adjust speed before testing

**Custom Positions:**
- Slider to set any angle (0-180°)
- Click "Move to Position" to test

**Emotion Simulation:**
- Test POSITIVE gesture (hand opens)
- Test NEUTRAL gesture (hand relaxes)
- Test NEGATIVE gesture (hand closes)

### 5. **Arduino Enhanced Commands**

**Original Commands:**
```
OPEN    - Open hand with default speed
CLOSE   - Close hand with default speed
```

**New Commands:**
```
OPEN:speed      - Open with custom speed (1-10)
CLOSE:speed     - Close with custom speed (1-10)
RELAX           - Move to relaxed position (90°)
POSITION:angle  - Move to specific angle (0-180)
SPEED:value     - Set default speed (1-10)
STATUS          - Report current servo positions
```

**Examples:**
```
OPEN:8          → Open hand quickly
CLOSE:2         → Close hand slowly
POSITION:45     → Move to 45° position
SPEED:6         → Set default speed to 6
STATUS          → Print current positions
```

## Dashboard Usage

### Control Panel Tab
1. **Automation Settings** - Enable/disable emotion-driven control
2. **Arduino Hand Control** - Manual connection and testing
3. **System Status** - Shows current Arduino connection
4. **Motion Settings** (NEW)
   - Adjust global speed (1-10)
   - Set emotion-specific speeds
   - Configure motion intensity
   - Save settings

### Motion Testing Section (NEW)
1. **Preset Gestures**
   - Select from OPEN, RELAX, CLOSE
   - Adjust test speed
   - Click to execute

2. **Custom Positions**
   - Use slider to set any angle (0-180)
   - Test specific positions

3. **Emotion Simulation**
   - Test how positive emotion looks
   - Test how negative emotion looks
   - Test neutral state

## Configuration File

Settings are saved to `motion_config.json`:

```json
{
  "motion": {
    "speed": 7,           // Default speed (1-10)
    "intensity": 5,       // Close position in degrees (0-10)
    "smoothness": 20,     // Steps for smooth motion (1-100)
    "delay_between_commands": 0.5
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

## Workflow: Setting Up Motion

1. **Start Dashboard**
   ```bash
   python -m streamlit run streamlit_dashboard.py
   ```

2. **Go to Control Panel Tab**

3. **Adjust Motion Settings**
   - Set global speed to desired value
   - Customize emotion-specific speeds
   - Save settings

4. **Test with Motion Testing Section**
   - Try preset gestures
   - Test custom positions
   - Simulate emotion responses

5. **Enable Automation**
   - Toggle "Automation" ON
   - Go to Live Monitor tab
   - Watch hand respond to emotion changes!

## Speed Recommendations

| Speed | Use Case | Notes |
|-------|----------|-------|
| 1-3 | Presentations | Slow, dramatic movements good for demos |
| 4-6 | Research | Balanced speed, shows clear motion |
| 7-8 | **DEFAULT** | Good balance of speed and smoothness |
| 9-10 | Real-time games | Quick response to emotion changes |

## Examples

### Fast Response to Emotions
```
1. Set Global Speed to 9
2. Set POSITIVE Speed to 10
3. Set NEGATIVE Speed to 10
4. Enable Automation
→ Hand responds very quickly to emotion changes
```

### Smooth Presentation
```
1. Set Global Speed to 3
2. Set POSITIVE Speed to 2
3. Set NEGATIVE Speed to 2
4. Enable Automation
→ Hand moves slowly and deliberately
```

### Custom Gesture Mapping
```
1. Test POSITION:45 (half-open hand)
2. In motion_config.json, change "OPEN" to "POSITION:45"
3. Now positive emotions trigger half-open gesture
```

## Troubleshooting

**Hand not responding to emotion changes:**
1. Check "Automation" is toggled ON
2. Check Arduino is connected (status shows ✅)
3. Test with "Emotion Simulation" buttons
4. Check confidence threshold is met

**Motion is jerky/not smooth:**
1. Lower the speed value (smoother but slower)
2. Check Arduino servo power supply
3. Verify USB cable connection quality

**Commands not reaching Arduino:**
1. Click "Try Reconnecting Now" in Control Panel
2. Unplug Arduino, wait 10 seconds, plug back in
3. Run `python reset_arduino.py`

**Speed changes not taking effect:**
1. Click "Save Motion Settings" button
2. Restart dashboard
3. Check motion_config.json file exists

## Technical Details

### Motion Calculation
- Speed 1-10 is mapped to 50-10 movement steps
- More steps = smoother motion = slower
- Fewer steps = faster but potentially jerky
- Optimal: 20-30 steps for smooth appearance

### Command Queue
- Commands are queued in a background thread
- Prevents blocking the UI
- Debounces rapid repeated commands
- Max 0.5s between identical commands

### Arduino Timing
```
Speed 1: 5ms delay, 50 steps = 250ms total
Speed 5: 15ms delay, 30 steps = 450ms total  
Speed 10: 30ms delay, 10 steps = 300ms total
```

## Files Modified

1. **arduino/robotic_hand/robotic_hand.ino** - Enhanced firmware
2. **utils/arduino_hand.py** - Added speed/position methods
3. **streamlit_dashboard.py** - Motion Settings UI
4. **motion_config.py** - Configuration management

## Next Steps

- Extend to individual finger control
- Add emotion-based intensity mapping
- Support gesture sequences
- Add motion recording/playback
- Implement swipe/wave gestures