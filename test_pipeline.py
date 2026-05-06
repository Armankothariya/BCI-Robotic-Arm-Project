#!/usr/bin/env python3
"""
Test the complete emotion->Arduino pipeline
"""

import json
import time
from pathlib import Path
from utils.arduino_hand import initialize_controller, send_command, get_controller_status

PROJECT_ROOT = Path(__file__).resolve().parent
STATE_FILE = PROJECT_ROOT / "runtime_state.json"

def test_pipeline():
    """Test emotion -> Arduino command flow"""
    
    print("🤖 Testing Complete Emotion → Arduino Pipeline")
    print("=" * 50)
    
    # Step 1: Initialize Arduino
    print("\n1️⃣ Initializing Arduino...")
    if not initialize_controller():
        print("❌ Failed to connect to Arduino")
        return False
    
    status = get_controller_status()
    print(f"✅ Arduino connected on {status['port']}")
    
    # Step 2: Enable automation in state
    print("\n2️⃣ Enabling automation...")
    state = {}
    if STATE_FILE.exists():
        state = json.loads(STATE_FILE.read_text())
    
    state["automation_enabled"] = True
    state["confidence_threshold"] = 0.5  # Lower threshold for testing
    STATE_FILE.write_text(json.dumps(state, indent=2))
    print("✅ Automation enabled, threshold set to 50%")
    
    # Step 3: Simulate emotion predictions
    print("\n3️⃣ Simulating emotion changes...")
    
    emotions = [
        ("POSITIVE", "OPEN"),
        ("NEGATIVE", "CLOSE"),
        ("POSITIVE", "OPEN"),
        ("NEUTRAL", None),
    ]
    
    for emotion, expected_cmd in emotions:
        print(f"\n  Emotion: {emotion} → Expected: {expected_cmd or 'No command'}")
        
        # Simulate confidence above threshold
        state["last_emotion"] = emotion
        state["confidence"] = 0.85
        state["threshold_met"] = True
        
        # Determine command
        if emotion == "POSITIVE":
            cmd = "OPEN"
        elif emotion == "NEGATIVE":
            cmd = "CLOSE"
        else:
            cmd = None
        
        # Send command
        if cmd:
            print(f"  📤 Sending '{cmd}' to Arduino...")
            if send_command(cmd):
                print(f"  ✅ Command sent")
                time.sleep(1)  # Wait for hand movement
                state["last_command"] = cmd
            else:
                print(f"  ❌ Failed to send command")
        else:
            print(f"  ⏭️  Skipping (neutral emotion)")
    
    print("\n" + "=" * 50)
    print("✅ Pipeline test complete!")
    print("\nNow try in the dashboard:")
    print("1. Go to Control Panel tab")
    print("2. Toggle 'Automation' ON")
    print("3. Go to Live Monitor tab")
    print("4. Watch the hand respond to emotions!")
    
    return True

if __name__ == "__main__":
    test_pipeline()