#!/usr/bin/env python
"""
Arduino Connection Manager for BCI Dashboard
Handles reconnection logic and port management.
"""

import sys
import time
import logging
from pathlib import Path

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

def force_close_locked_ports():
    """Force close any applications locking serial ports."""
    import subprocess
    import platform
    
    logger.info("Attempting to release COM3 port...")
    
    try:
        if platform.system() == 'Windows':
            # Kill Python processes
            subprocess.run(['taskkill', '/F', '/IM', 'python.exe'], 
                         capture_output=True, timeout=5)
            time.sleep(1)
            
            # Try to use netstat to find what's using the port (advanced)
            logger.info("Waiting for port to be released...")
            time.sleep(3)
    except Exception as e:
        logger.warning(f"Could not force close: {e}")

def test_connection_simple():
    """Simple test without retry logic."""
    try:
        import serial
        import serial.tools.list_ports
        
        # Find Arduino
        ports = [p.device for p in serial.tools.list_ports.comports()]
        logger.info(f"Available ports: {ports}")
        
        if "COM3" not in ports:
            logger.error("COM3 not found")
            return False
        
        # Try to open
        logger.info("Connecting to COM3...")
        ser = serial.Serial("COM3", 9600, timeout=2)
        logger.info("✅ Connected!")            
        time.sleep(2)
        
        # Send test command
        ser.write(b'OPEN\n')
        time.sleep(1)
        
        response = ser.readline().decode('utf-8', errors='ignore').strip()
        logger.info(f"Response: {response}")
        
        ser.close()
        logger.info("✅ Test passed!")
        return True
        
    except PermissionError:
        logger.error("❌ Port is locked (Permission denied)")
        logger.error("Solution: Unplug Arduino USB and plug back in")
        return False
    except Exception as e:
        logger.error(f"❌ Error: {e}")
        return False

def main():
    """Main connection manager."""
    import argparse
    
    parser = argparse.ArgumentParser(description="Arduino Connection Manager")
    parser.add_argument('--force', action='store_true', help='Force close processes')
    parser.add_argument('--test', action='store_true', help='Test connection')
    parser.add_argument('--reset', action='store_true', help='Reset and reconnect')
    
    args = parser.parse_args()
    
    if args.force or args.reset:
        force_close_locked_ports()
    
    if args.test or args.reset:
        if test_connection_simple():
            logger.info("\n✅ Arduino is ready!")
            logger.info("Run: python -m streamlit run streamlit_dashboard.py")
            return 0
        else:
            logger.error("\n❌ Arduino connection still failing")
            return 1
    
    # Default: just test
    return 0 if test_connection_simple() else 1

if __name__ == "__main__":
    sys.exit(main())