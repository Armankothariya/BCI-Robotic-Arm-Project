#!/usr/bin/env python3
"""
Arduino Connection Troubleshooter
Helps identify and fix Arduino connection issues for BCI robotic hand.
"""

import serial
import serial.tools.list_ports
import time
import subprocess
import sys
import os

def check_ports():
    """Check available serial ports."""
    print("[CHECK] Checking available serial ports...")
    ports = list(serial.tools.list_ports.comports())
    if not ports:
        print("[ERROR] No serial ports found!")
        return False

    print(f"[OK] Found {len(ports)} serial port(s):")
    arduino_ports = []
    for p in ports:
        print(f"  {p.device}: {p.description}")
        if 'arduino' in p.description.lower() or 'usb serial' in p.description.lower():
            arduino_ports.append(p.device)

    if arduino_ports:
        print(f"[TARGET] Likely Arduino ports: {arduino_ports}")
        return arduino_ports[0]  # Return first likely Arduino port
    else:
        print("[WARN] No obvious Arduino ports found")
        return ports[0].device if ports else None

def test_port_connection(port):
    """Test if we can connect to the port."""
    print(f"\n[CONN] Testing connection to {port}...")

    # Check if port is in use
    try:
        # Try to open port briefly
        ser = serial.Serial(port, 9600, timeout=1)
        ser.close()
        print("[OK] Port is available")
        return True
    except PermissionError:
        print("[ERROR] Port is in use (Permission denied)")
        print("[INFO] Solutions:")
        print("   1. Close Arduino IDE Serial Monitor")
        print("   2. Close any other serial terminal programs")
        print("   3. Unplug and replug Arduino USB cable")
        print("   4. Restart Arduino IDE if needed")
        return False
    except Exception as e:
        print(f"[ERROR] Error accessing port: {e}")
        return False

def test_arduino_communication(port):
    """Test full Arduino communication."""
    print(f"\n[COMM] Testing Arduino communication on {port}...")

    try:
        ser = serial.Serial(port, 9600, timeout=2)
        print("[OK] Connected to Arduino")

        # Wait for Arduino to reset
        print("[WAIT] Waiting for Arduino startup...")
        time.sleep(3)

        # Read startup messages
        startup_messages = []
        while ser.in_waiting > 0:
            msg = ser.readline().decode('utf-8').strip()
            if msg:
                startup_messages.append(msg)
                print(f"[DATA] Arduino: {msg}")

        if not startup_messages:
            print("[WARN] No startup messages received")
        else:
            print("[OK] Arduino is responding")

        # Test OPEN command
        print("\n[TEST] Testing OPEN command...")
        ser.write(b'OPEN\n')
        time.sleep(1)
        response = ser.readline().decode('utf-8').strip()
        if response:
            print(f"[DATA] Response: {response}")
        else:
            print("[WARN] No response to OPEN command")

        # Test CLOSE command
        print("\n[TEST] Testing CLOSE command...")
        ser.write(b'CLOSE\n')
        time.sleep(1)
        response = ser.readline().decode('utf-8').strip()
        if response:
            print(f"[DATA] Response: {response}")
        else:
            print("[WARN] No response to CLOSE command")

        ser.close()
        print("[OK] Communication test completed")
        return True

    except Exception as e:
        print(f"[ERROR] Communication test failed: {e}")
        return False

def check_processes_using_port():
    """Check what processes might be using the serial port."""
    print("\n[PROC] Checking for processes using serial ports...")

    try:
        # On Windows, we can check for common programs
        result = subprocess.run(['tasklist'], capture_output=True, text=True)
        processes = result.stdout.lower()

        suspicious_processes = []
        for proc in ['arduino', 'putty', 'teraterm', 'realterm', 'serial', 'com']:
            if proc in processes:
                suspicious_processes.append(proc)

        if suspicious_processes:
            print("[WARN] Found potentially conflicting processes:")
            for proc in suspicious_processes:
                print(f"   - {proc}")
            print("[INFO] Try closing these applications")
        else:
            print("[OK] No obvious conflicting processes found")

    except Exception as e:
        print(f"[WARN] Could not check processes: {e}")

def main():
    print("Arduino Connection Troubleshooter")
    print("=" * 40)

    # Step 1: Check ports
    arduino_port = check_ports()
    if not arduino_port:
        print("\n[ERROR] No serial ports found. Please:")
        print("   1. Connect your Arduino")
        print("   2. Make sure it's powered on")
        print("   3. Check USB cable connection")
        return

    # Step 2: Test port access
    if not test_port_connection(arduino_port):
        check_processes_using_port()
        print("\n[INFO] To fix port access issues:")
        print("   1. Close ALL Arduino IDE windows")
        print("   2. Close any Serial Monitor windows")
        print("   3. Close other terminal/serial programs")
        print("   4. Unplug Arduino USB, wait 10s, plug back in")
        print("   5. Restart computer if needed")
        return

    # Step 3: Test Arduino communication
    if test_arduino_communication(arduino_port):
        print("\n[SUCCESS] Arduino is working correctly!")
        print("   You can now run the BCI dashboard:")
        print("   python -m streamlit run streamlit_dashboard.py")
    else:
        print("\n[ERROR] Arduino communication failed.")
        print("   Possible issues:")
        print("   1. Wrong Arduino code uploaded")
        print("   2. Arduino not powered properly")
        print("   3. Servo motors not connected")
        print("   4. Wrong baud rate (should be 9600)")
        print("   5. Check Arduino serial monitor for error messages")

if __name__ == "__main__":
    main()