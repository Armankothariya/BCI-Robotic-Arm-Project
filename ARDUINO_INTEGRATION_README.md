# 🤖 Arduino Robotic Hand Integration

This document describes the integration of an Arduino-controlled robotic hand with the BCI emotion classification system.

## Hardware Setup

### Components
- **Arduino UNO** microcontroller
- **5 servo motors** (fingers: thumb, index, middle, ring, pinky)
- **External 5V power supply** for servos (common ground with Arduino)

### Pin Connections
| Finger  | Servo Pin | Arduino Pin |
|---------|-----------|-------------|
| Thumb   | SIG       | 3           |
| Index   | SIG       | 5           |
| Middle  | SIG       | 6           |
| Ring    | SIG       | 9           |
| Pinky   | SIG       | 10          |

### Power Requirements
- Arduino: Powered via USB
- Servos: External 5V supply (recommended 1A+ for 5 servos)
- **Important:** Connect common ground between Arduino and servo power supply

## Software Setup

### Arduino Code
Upload `arduino/robotic_hand.ino` to your Arduino UNO. The code:
- Listens for serial commands at 9600 baud
- Accepts "OPEN\n" and "CLOSE\n" commands
- Provides smooth servo movement (not abrupt)
- Initializes hand to open position on startup

### Python Dependencies
Add `pyserial>=3.5` to `requirements.txt`:
```bash
pip install pyserial
```

### Serial Communication
- **Default Port:** COM3 (Windows) - modify in code if different
- **Baud Rate:** 9600
- **Auto-detection:** Attempts to find Arduino port automatically
- **Thread-safe:** Commands are queued and sent in background thread

## Emotion Mapping

| Emotion  | Arduino Command | Hand Action          |
|----------|-----------------|----------------------|
| POSITIVE | "OPEN\n"       | Smoothly opens hand  |
| NEGATIVE | "CLOSE\n"      | Smoothly closes hand |
| NEUTRAL  | None           | No movement          |

## Dashboard Integration

### Automatic Control
When automation is enabled in the dashboard:
1. Emotion is predicted from EEG data
2. If confidence > threshold, command is sent to Arduino
3. Hand responds in real-time to emotional state

### Manual Control
Use the Control Panel tab to:
- Send manual OPEN/CLOSE commands
- Check Arduino connection status
- Reconnect if connection is lost

### Safety Features
- **Debouncing:** Prevents spamming commands (0.5s cooldown)
- **Confidence Threshold:** Only sends commands when prediction confidence is high
- **Connection Handling:** Gracefully handles disconnections
- **Queue Management:** Commands are queued if Arduino is busy

## Usage

1. **Hardware Assembly:** Connect servos to Arduino pins and power supply
2. **Upload Code:** Flash `robotic_hand.ino` to Arduino
3. **Install Dependencies:** `pip install -r requirements.txt`
4. **Run Dashboard:** `streamlit run streamlit_dashboard.py`
5. **Enable Automation:** Use Control Panel to enable automation
6. **Monitor:** Watch real-time emotion predictions and hand responses

## Troubleshooting

### Arduino Not Connecting
- Check USB cable and port
- Verify correct COM port in code
- Ensure no other program is using the serial port
- Try different baud rates if needed

### Hand Not Responding
- Check servo power supply (5V, sufficient current)
- Verify servo connections and pin assignments
- Test with manual commands in Control Panel
- Check Arduino serial monitor for error messages

### Commands Not Sending
- Ensure automation is enabled
- Check confidence threshold settings
- Verify Arduino module is loaded (`_ARDUINO_AVAILABLE = True`)
- Check dashboard logs for error messages

## Technical Details

### Serial Protocol
- Commands: "OPEN\n", "CLOSE\n"
- Responses: Arduino echoes commands and status
- Timeout: 1 second for serial operations

### Threading
- Command queue processed in background thread
- Non-blocking UI updates
- Safe concurrent access to serial port

### State Management
- Runtime state tracks last commands and Arduino status
- Persistent logging of all commands and responses
- Session-based Arduino initialization

## Files Modified/Created

### New Files
- `arduino/robotic_hand.ino` - Arduino firmware
- `utils/arduino_hand.py` - Python serial communication module

### Modified Files
- `requirements.txt` - Added pyserial dependency
- `streamlit_dashboard.py` - Integrated Arduino control and UI

## Future Enhancements

- Add more gesture commands (wave, point, etc.)
- Implement position feedback from servos
- Add emergency stop functionality
- Support for different Arduino boards
- Wireless communication options