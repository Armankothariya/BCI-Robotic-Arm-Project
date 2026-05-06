# 🎮 Motion Control Quick Start

## 5-Minute Setup

### Step 1: Start Dashboard
```bash
python -m streamlit run streamlit_dashboard.py
```
Dashboard opens at `http://localhost:8501`

### Step 2: Go to Control Panel Tab
Click the "Control Panel" tab on the left side

### Step 3: Check Arduino Status
- Should see ✅ **STATUS: Arduino Connected (COM3)**
- If not: Click "Try Reconnecting Now"

### Step 4: Test Motion
In **Motion Testing** section:
1. Keep speed at default (7)
2. Click **"Test OPEN"** - hand should open
3. Click **"Test CLOSE"** - hand should close
4. Click **"Test RELAX"** - hand should go to middle position

### Step 5: Enable Emotion Control
1. Toggle **"Automation"** to ON
2. Go to **Live Monitor** tab
3. System starts: hand responds to emotions!

---

## Common Tasks

### Change Hand Speed
1. In **Motion Settings** → **Speed Control**
2. Drag **Global Speed** slider (1-10)
3. Click **Save Motion Settings**
4. Test buttons update speed immediately

### Different Speed for Each Emotion
1. In **Motion Settings** → **Speed Control**
2. Adjust **Positive Speed** slider (e.g., 8 for fast opening)
3. Adjust **Negative Speed** slider (e.g., 3 for slow closing)
4. Click **Save Motion Settings**

### Test Specific Hand Position
1. In **Motion Testing** → **Custom Position**
2. Drag slider to desired angle (0-180°)
3. Click **Move to Position**

### Make Emotions Less Intense
In **Motion Settings** → **Motion Intensity**:
- Drag **Intensity** slider left (0%)
- Hand will close less (stays more open)
- Click **Save Motion Settings**

### Reset to Defaults
1. Delete `motion_config.json` file
2. Restart dashboard
3. Defaults reload automatically

---

## Speed Guide

| Want | Setting |
|------|---------|
| Slow & smooth | 1-3 |
| Normal | **7** (default) |
| Very fast | 9-10 |

---

## Troubleshooting

**Hand opens but doesn't close:**
- Check Arduino power supply
- Run: `python manage_arduino.py --test`

**Settings don't save:**
- Ensure file permissions on folder
- Try different location for config

**Automation enabled but hand doesn't move:**
- Check emotion confidence > 70%
- Verify Arduino connected (test buttons first)
- Watch Live Monitor log for errors

---

## Python API (for scripting)

```python
from utils.arduino_hand import *
from motion_config import load_config, save_config

# Initialize
initialize_controller()

# Manual commands
send_command("OPEN")                    # Open with default speed
send_command_with_speed("CLOSE", 3)    # Close slowly
move_to_position(90)                    # Move to middle
relax_hand()                            # Go to neutral

# Emotion-based
send_emotion_command("positive", 8)     # Open with speed 8
send_emotion_command("negative", 3)     # Close with speed 3

# Configuration
config = load_config()
config['motion']['speed'] = 8
save_config(config)

# Status
get_status()                            # Print servo positions
```

---

## Examples

### Presentation Mode (Slow & Smooth)
```
1. Control Panel → Motion Settings
2. Set Global Speed = 2
3. Set Intensity = 20%
4. Save, enable automation
→ Hand moves slowly, clearly on camera
```

### Real-Time Game Mode (Fast Response)
```
1. Control Panel → Motion Settings  
2. Set Global Speed = 10
3. Set Intensity = 100%
4. Save, enable automation
→ Hand responds instantly to emotions
```

### Research Mode (Adjustable)
```
1. Control Panel → Motion Settings
2. Set Positive Speed = 5 (careful opening)
3. Set Negative Speed = 8 (quick closing)
4. Test with emotion simulation buttons
5. Fine-tune and save
```

---

## File Locations

- Config file: `motion_config.json` (auto-created)
- Arduino code: `arduino/robotic_hand/robotic_hand.ino`
- Python module: `utils/arduino_hand.py`
- Dashboard: `streamlit_dashboard.py`

---

## Need Help?

Check these files for detailed info:
- **Setup Issues**: `README.md`
- **Architecture**: `DASHBOARD_DATA_ARCHITECTURE.md`
- **Full Details**: `MOTION_CONTROL_GUIDE.md`
- **Troubleshooting**: `troubleshoot_arduino.py` (run to diagnose)