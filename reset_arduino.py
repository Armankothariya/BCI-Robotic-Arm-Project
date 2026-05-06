#!/usr/bin/env python3
"""
Arduino Port Reset Utility
Force close applications using COM3 and reset the connection.
"""

import subprocess
import time
import sys
import os

def kill_process_by_name(name):
    """Kill all processes matching a name."""
    try:
        print(f"Kiling {name} processes...")
        subprocess.run(['taskkill', '/F', '/IM', name], capture_output=True)
        time.sleep(0.5)
    except Exception as e:
        print(f"Could not kill {name}: {e}")

def reset_com_port(port="COM3"):
    """Reset a COM port by closing any open connections."""
    print(f"Resetting {port}...")
    
    # Kill common serial port applications
    apps_to_kill = [
        "Arduino.exe",        # Arduino IDE
        "pythonw.exe",        # Python GUI apps
        "python.exe",         # Python console apps (be careful!)
    ]
    
    for app in apps_to_kill:
        kill_process_by_name(app)
    
    # Wait for port to be released
    time.sleep(2)
    print(f"Port should be released")

def test_connection():
    """Test if Arduino can connect now."""
    print(f"\nTesting Arduino connection...")
    
    try:
        import serial
        import serial.tools.list_ports
        
        ports = [p.device for p in serial.tools.list_ports.comports()]
        print(f"Available ports: {ports}")
        
        if "COM3" not in ports:
            print("COM3 not found!")
            return False
        
        # Try to open COM3
        ser = serial.Serial("COM3", 9600, timeout=2)
        print("Successfully opened COM3!")
        
        time.sleep(2)
        
        # Send test command
        print("Sending OPEN command...")
        ser.write(b'OPEN\n')
        time.sleep(1)
        
        if ser.in_waiting > 0:
            response = ser.readline().decode('utf-8').strip()
            print(f"Arduino response: {response}")
        
        ser.close()
        print("Connection successful!")
        return True
        
    except PermissionError:
        print("Port still locked! Try this:")
        print("   1. Close Arduino IDE completely")
        print("   2. Close any Serial Monitor windows")
        print("   3. Unplug Arduino USB cable")
        print("   4. Wait 30 seconds")
        print("   5. Plug Arduino USB cable back in")
        print("   6. Run this script again")
        return False
    except Exception as e:
        print(f"Error: {e}")
        return False

def main():
    print("Arduino Port Reset Utility")
    print("=" * 50)
    
    # Option 1: Quick reset
    print("\nAttempting quick reset...")
    time.sleep(1)
    
    if test_connection():
        print("\nReady to use!")
        print("Run: python -m streamlit run streamlit_dashboard.py")
        return
    
    # Option 2: Kill applications
    print("\nAttempting aggressive reset...")
    reset_com_port()
    time.sleep(2)
    
    if test_connection():
        print("\nReady to use!")
        print("Run: python -m streamlit run streamlit_dashboard.py")
        return
    
    print("\nFailed to reset Arduino connection")
    print("\nMANUAL RESET REQUIRED:")
    print("   1. Unplug Arduino USB cable from computer")
    print("   2. Wait 30 seconds")
    print("   3. Plug Arduino USB cable back in")
    print("   4. Wait another 10 seconds")
    print("   5. Run this script again: python reset_arduino.py")

if __name__ == "__main__":
    main()