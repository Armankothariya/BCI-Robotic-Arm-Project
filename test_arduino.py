#!/usr/bin/env python3
"""
Test script for Arduino Robotic Hand Controller
Run this to test the serial communication without the full dashboard.
"""

import time
import sys
import os

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from utils.arduino_hand import initialize_controller, send_command, get_controller_status

def test_arduino_connection():
    """Test Arduino connection and basic commands."""
    print("🤖 Testing Arduino Robotic Hand Controller")
    print("=" * 50)

    # Initialize controller
    print("🔌 Initializing Arduino controller...")
    if initialize_controller():
        print("✅ Connected successfully!")
    else:
        print("❌ Failed to connect. Check Arduino connection and port.")
        return False

    # Get status
    status = get_controller_status()
    print(f"📊 Status: {status}")

    # Test commands
    commands = ["OPEN", "CLOSE", "OPEN", "CLOSE"]

    print("\n🚀 Testing commands...")
    for cmd in commands:
        print(f"📤 Sending: {cmd}")
        if send_command(cmd):
            print("✅ Command sent successfully")
        else:
            print("❌ Failed to send command")
        time.sleep(2)  # Wait for hand movement

    print("\n✨ Test completed!")
    return True

if __name__ == "__main__":
    try:
        test_arduino_connection()
    except KeyboardInterrupt:
        print("\n🛑 Test interrupted by user")
    except Exception as e:
        print(f"❌ Test failed with error: {e}")