#include <Servo.h>

// BCI-Robotic Hand Firmware v3.3 (Professional Edition)
// Features: Staggered Actuation, Non-Blocking Serial, Heartbeat Status

#define THUMB_PIN  3   // Primary Control
#define INDEX_PIN  5
#define MIDDLE_PIN 6
#define RING_PIN   9
#define PINKY_PIN  10
#define LED_PIN    13

Servo servos[5];
int currentPos[5] = {0, 0, 0, 0, 0};
int targetPos[5]  = {0, 0, 0, 0, 0};
const int pins[]  = {THUMB_PIN, INDEX_PIN, MIDDLE_PIN, RING_PIN, PINKY_PIN};

String inputBuffer = "";
unsigned long lastStep = 0;
unsigned long lastHeartbeat = 0;
int stepDelay = 15;
bool isMoving = false;

void setup() {
  Serial.begin(9600);
  pinMode(LED_PIN, OUTPUT);
  
  // High-safety initialization sequence
  for(int i=0; i<5; i++) {
    servos[i].attach(pins[i]);
    servos[i].write(0); // Start Open
    currentPos[i] = 0;
    targetPos[i] = 0;
    delay(150); // Prevent power surge during boot
  }
  
  Serial.println("BCI_HAND_V3.3_READY");
}

void loop() {
  // 1. FAST NON-BLOCKING SERIAL
  while (Serial.available() > 0) {
    char c = Serial.read();
    if (c == '\n' || c == '\r') {
      if (inputBuffer.length() > 0) {
        handleCommand(inputBuffer);
        inputBuffer = "";
      }
    } else {
      inputBuffer += c;
    }
  }

  // 2. SMOOTH STAGGERED ACTUATION
  unsigned long now = millis();
  if (isMoving && (now - lastStep >= (unsigned long)stepDelay)) {
    lastStep = now;
    bool reached = true;
    
    for (int i=0; i<5; i++) {
      if (currentPos[i] != targetPos[i]) {
        reached = false;
        if (currentPos[i] < targetPos[i]) currentPos[i]++;
        else currentPos[i]--;
        
        servos[i].write(currentPos[i]);
        delayMicroseconds(600); // Critical power-spike protection
      }
    }
    
    if (reached) {
      isMoving = false;
      Serial.println("STATUS:REACHED");
      digitalWrite(LED_PIN, LOW);
    }
  }

  // 3. SYSTEM HEARTBEAT (Every 5s)
  if (now - lastHeartbeat >= 5000) {
    lastHeartbeat = now;
    Serial.print("HEARTBEAT:OK:POS:");
    Serial.println(currentPos[0]); // Report thumb position
  }
}

void handleCommand(String cmd) {
  cmd.toUpperCase();
  int colon = cmd.indexOf(':');
  String action = (colon != -1) ? cmd.substring(0, colon) : cmd;
  String val = (colon != -1) ? cmd.substring(colon + 1) : "";

  if (action == "OPEN") {
    setGlobalTarget(0, val.length() > 0 ? val.toInt() : 7);
    Serial.println("ACK:OPENING");
  } 
  else if (action == "CLOSE") {
    setGlobalTarget(180, val.length() > 0 ? val.toInt() : 7);
    Serial.println("ACK:CLOSING");
  } 
  else if (action == "RELAX") {
    setGlobalTarget(90, 5);
    Serial.println("ACK:RELAXING");
  }
}

void setGlobalTarget(int pos, int speed) {
  speed = constrain(speed, 1, 10);
  stepDelay = map(speed, 1, 10, 30, 2); // 30ms (slow) to 2ms (fast)
  for (int i=0; i<5; i++) targetPos[i] = constrain(pos, 0, 180);
  isMoving = true;
  digitalWrite(LED_PIN, HIGH);
}
