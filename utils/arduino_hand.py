"""
Arduino Robotic Hand Controller
Handles serial communication with Arduino UNO for controlling 5-servo robotic hand.
"""

import serial
import serial.tools.list_ports
import time
import threading
import logging
from typing import Optional, Callable

logger = logging.getLogger(__name__)

class ArduinoHandController:
    """
    Controller for Arduino-based robotic hand with 5 servo motors.
    Provides thread-safe serial communication and command queuing.
    """

    def __init__(self, port: str = "COM3", baudrate: int = 9600, timeout: float = 1.0):
        """
        Initialize the Arduino hand controller.

        Args:
            port: Serial port (default COM3 for Windows)
            baudrate: Communication speed (default 9600)
            timeout: Serial timeout in seconds
        """
        self.port = port
        self.baudrate = baudrate
        self.timeout = timeout
        self.serial_conn: Optional[serial.Serial] = None
        self.connected = False
        self.last_command_time = 0
        self.command_cooldown = 0.5  # Minimum time between commands (seconds)
        self._lock = threading.Lock()

        # Command queue for thread safety
        self.command_queue = []
        self.queue_thread: Optional[threading.Thread] = None
        self.stop_queue = False

    def connect(self) -> bool:
        """
        Establish connection to Arduino with improved retry logic.

        Returns:
            True if connection successful, False otherwise
        """
        for attempt in range(3):
            try:
                # Check if port exists
                available_ports = [p.device for p in serial.tools.list_ports.comports()]
                if self.port not in available_ports:
                    logger.error(f"Port {self.port} not found. Available ports: {available_ports}")
                    return False

                logger.debug(f"Connecting to {self.port} (attempt {attempt + 1}/3)")

                # Try to open port
                self.serial_conn = serial.Serial(
                    port=self.port,
                    baudrate=self.baudrate,
                    timeout=self.timeout,
                    write_timeout=self.timeout
                )
                time.sleep(2)  # Wait for Arduino to reset

                # Test connection by reading any startup messages
                if self.serial_conn.in_waiting > 0:
                    startup_msg = self.serial_conn.readline().decode('utf-8').strip()
                    logger.info(f"Arduino startup: {startup_msg}")

                self.connected = True
                logger.info(f"✅ Connected to Arduino on {self.port}")

                # Start command processing thread
                self.stop_queue = False
                self.queue_thread = threading.Thread(target=self._process_command_queue, daemon=True)
                self.queue_thread.start()

                return True

            except PermissionError as e:
                logger.warning(f"Port locked (attempt {attempt + 1}/3). Close Arduino IDE or other serial apps.")
                if attempt < 2:
                    time.sleep(2)  # Wait before retry
                else:
                    logger.error(f"❌ Cannot access {self.port}. Port is in use!")
                    self.connected = False
                    return False

            except serial.SerialException as e:
                logger.warning(f"Serial error (attempt {attempt + 1}/3): {e}")
                if attempt < 2:
                    time.sleep(2)  # Wait before retry
                else:
                    logger.error(f"❌ Failed to connect to Arduino: {e}")
                    self.connected = False
                    return False

        self.connected = False
        return False

    def disconnect(self):
        """Close the serial connection."""
        self.stop_queue = True
        if self.queue_thread and self.queue_thread.is_alive():
            self.queue_thread.join(timeout=1.0)

        if self.serial_conn and self.serial_conn.is_open:
            self.serial_conn.close()
        self.connected = False
        logger.info("Disconnected from Arduino")

    def send_command(self, command: str) -> bool:
        """
        Send a command to the Arduino (thread-safe).

        Args:
            command: Command string ("OPEN", "CLOSE", "RELAX", "POSITION:angle", "SPEED:value", "STATUS")

        Returns:
            True if command queued successfully, False otherwise
        """
        if not self.connected:
            logger.warning("Not connected to Arduino, cannot send command")
            return False

        # Debounce commands; do not silently swallow sends.
        current_time = time.time()
        if current_time - self.last_command_time < self.command_cooldown:
            logger.debug("Command rate limit active")
            return False

        with self._lock:
            # Clear old queued commands so we immediately preempt with the latest emotion
            self.command_queue.clear()
            self.command_queue.append(command)
            logger.debug(f"Queued immediate command: {command}")
            return True

    def send_command_with_speed(self, action: str, speed: int = 5) -> bool:
        """
        Send OPEN or CLOSE command with speed parameter.

        Args:
            action: "OPEN" or "CLOSE"
            speed: Speed 1-10 (1=slow, 10=fast)

        Returns:
            True if successful
        """
        speed = max(1, min(10, speed))  # Clamp between 1-10
        command = f"{action.upper()}:{speed}"
        return self.send_command(command)

    def move_to_position(self, angle: int) -> bool:
        """
        Move hand to specific angle position.

        Args:
            angle: Angle 0-180 degrees (0=open, 90=relax, 180=close)

        Returns:
            True if successful
        """
        angle = max(0, min(180, angle))  # Clamp between 0-180
        return self.send_command(f"POSITION:{angle}")

    def set_speed(self, speed: int) -> bool:
        """
        Set default movement speed.

        Args:
            speed: Speed 1-10 (1=slow, 10=fast)

        Returns:
            True if successful
        """
        speed = max(1, min(10, speed))  # Clamp between 1-10
        return self.send_command(f"SPEED:{speed}")

    def relax_hand(self) -> bool:
        """
        Move hand to relaxed position (90 degrees).

        Returns:
            True if successful
        """
        return self.send_command("RELAX")

    def run_hardware_test(self) -> bool:
        """
        Run the Arduino hardware diagnostic test.
        Moves each finger individually.

        Returns:
            True if successful
        """
        return self.send_command("TEST")

    def get_status(self) -> bool:
        """
        Request current hand status from Arduino.

        Returns:
            True if successful
        """
        return self.send_command("STATUS")

    def _process_command_queue(self):
        """Process commands from the queue in a separate thread."""
        while not self.stop_queue:
            command = None
            with self._lock:
                if self.command_queue:
                    command = self.command_queue.pop(0)

            if command:
                self._send_command_immediate(command)
                self.last_command_time = time.time()

            time.sleep(0.1)  # Small delay to prevent busy waiting

    def _send_command_immediate(self, command: str) -> bool:
        """
        Send command directly to Arduino.

        Args:
            command: Command string

        Returns:
            True if sent successfully, False otherwise
        """
        if not self.serial_conn or not self.serial_conn.is_open:
            logger.error("Serial connection not available")
            return False

        try:
            # Send command with newline
            full_command = f"{command}\n"
            self.serial_conn.write(full_command.encode('utf-8'))
            self.serial_conn.flush()

            # Wait for acknowledgment (optional) non-blocking
            if self.serial_conn.in_waiting > 0:
                time.sleep(0.01) # Give a tiny window for full message to arrive
                if self.serial_conn.in_waiting > 0:
                    response = self.serial_conn.read(self.serial_conn.in_waiting).decode('utf-8', errors='ignore').strip()
                    if response:
                        if "ERR:" in response:
                            logger.error(f"Arduino ERROR: {response}")
                        elif "ACK:" in response:
                            logger.info(f"Arduino ACK: {response.replace('ACK:', '').strip()}")
                        elif "STATUS:" in response:
                            logger.info(f"Arduino Status: {response.replace('STATUS:', '').strip()}")
                        elif "POS:" in response:
                            logger.debug(f"Arduino Positions: {response.replace('POS:', '').strip()}")
                        else:
                            logger.debug(f"Arduino response: {response}")

            logger.debug(f"Sent command: {command}")
            return True

        except serial.SerialException as e:
            logger.error(f"Error sending command '{command}': {e}")
            self.connected = False
            return False

    @staticmethod
    def find_arduino_port() -> Optional[str]:
        """
        Attempt to automatically find the Arduino port.

        Returns:
            Port name if found, None otherwise
        """
        ports = list(serial.tools.list_ports.comports())
        for port in ports:
            # Look for Arduino-specific identifiers
            if "Arduino" in port.description or "CH340" in port.description or "FT232" in port.description:
                return port.device
            # On Windows, COM ports are common for Arduino
            if port.device.startswith("COM"):
                return port.device
        return None

    def __del__(self):
        """Cleanup on destruction."""
        self.disconnect()


# Global controller instance
_controller: Optional[ArduinoHandController] = None

def find_arduino_port() -> Optional[str]:
    """
    Attempt to automatically find the Arduino port.

    Returns:
        Port name if found, None otherwise
    """
    return ArduinoHandController.find_arduino_port()

def initialize_controller(port: Optional[str] = None) -> bool:
    """
    Initialize the global Arduino controller.

    Args:
        port: Serial port to use, or None for automatic detection.

    Returns:
        True if initialization successful
    """
    global _controller

    if _controller:
        _controller.disconnect()

    ports_to_try = []
    if port and port.upper() != "AUTO":
        ports_to_try.append(port)

    auto_port = find_arduino_port()
    if auto_port and auto_port not in ports_to_try:
        ports_to_try.append(auto_port)

    available_ports = [p.device for p in serial.tools.list_ports.comports()]
    for available_port in available_ports:
        if available_port not in ports_to_try:
            ports_to_try.append(available_port)

    if not ports_to_try:
        logger.error("No serial ports available for Arduino initialization.")
        _controller = None
        return False

    for try_port in ports_to_try:
        logger.info(f"Trying to connect to Arduino on {try_port}...")
        _controller = ArduinoHandController(port=try_port)

        if _controller.connect():
            logger.info(f"Successfully connected to Arduino on {try_port}")
            return True
        else:
            logger.warning(f"Failed to connect on {try_port}")

    logger.error("Could not connect to Arduino on any port")
    _controller = None
    return False

def send_command(command: str) -> bool:
    """
    Send command to Arduino using global controller.

    Args:
        command: "OPEN", "CLOSE", "RELAX", "POSITION:angle", "SPEED:speed", "STATUS"
                 Examples: "OPEN", "CLOSE:8", "POSITION:45", "SPEED:7"

    Returns:
        True if sent successfully
    """
    global _controller

    if not _controller or not _controller.connected:
        logger.warning("Arduino controller not initialized or not connected")
        return False

    return _controller.send_command(command)

def send_command_with_speed(action: str, speed: int = 5) -> bool:
    """
    Send OPEN or CLOSE command with speed parameter.
    
    Args:
        action: "OPEN" or "CLOSE"
        speed: Speed 1-10 (1=slow, 10=fast)
        
    Returns:
        True if sent successfully
    """
    global _controller
    
    if not _controller or not _controller.connected:
        logger.warning("Arduino controller not initialized or not connected")
        return False
        
    return _controller.send_command_with_speed(action, speed)

def send_emotion_command(emotion: str, speed: int = 7) -> bool:
    """
    Send command based on detected emotion.

    Args:
        emotion: "positive", "negative", or "neutral"
        speed: Movement speed 1-10 (default 7 for good balance)

    Returns:
        True if sent successfully
    """
    global _controller

    if not _controller or not _controller.connected:
        return False

    emotion_lower = emotion.lower()
    if emotion_lower == "positive":
        return _controller.send_command_with_speed("OPEN", speed)
    elif emotion_lower == "negative":
        return _controller.send_command_with_speed("CLOSE", speed)
    elif emotion_lower == "neutral":
        return _controller.relax_hand()
    else:
        logger.debug(f"Unknown emotion '{emotion}' - no command sent")
        return False

def move_to_position(angle: int) -> bool:
    """
    Move hand to specific angle position.

    Args:
        angle: 0-180 degrees (0=open, 90=relax, 180=close)

    Returns:
        True if successful
    """
    global _controller
    if not _controller or not _controller.connected:
        return False
    return _controller.move_to_position(angle)

def set_hand_speed(speed: int) -> bool:
    """
    Set default hand movement speed.

    Args:
        speed: 1-10 (1=slow, 10=fast)

    Returns:
        True if successful
    """
    global _controller
    if not _controller or not _controller.connected:
        return False
    return _controller.set_speed(speed)

def relax_hand() -> bool:
    """Relax hand to neutral position."""
    global _controller
    if not _controller or not _controller.connected:
        return False
    return _controller.relax_hand()

def run_hardware_test() -> bool:
    """Run Arduino hardware diagnostic test."""
    global _controller
    if not _controller or not _controller.connected:
        return False
    return _controller.run_hardware_test()

def get_controller_status() -> dict:
    """
    Get status of the Arduino controller.

    Returns:
        Dictionary with connection status and info
    """
    global _controller

    if not _controller:
        return {"connected": False, "port": None, "error": "Not initialized"}

    return {
        "connected": _controller.connected,
        "port": _controller.port,
        "queue_size": len(_controller.command_queue) if _controller else 0
    }