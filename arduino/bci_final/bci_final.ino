#include <Servo.h>

// BCI_FINAL_READY - V2 (Flexible Protocol)
#define THUMB_PIN 3
Servo thumb;

void setup() {
  Serial.begin(9600);
  thumb.attach(THUMB_PIN);
  thumb.write(90); // Start at Neutral
  Serial.println("BCI_FINAL_READY");
}

void loop() {
  if (Serial.available() > 0) {
    String input = Serial.readStringUntil('\n');
    input.trim();
    input.toUpperCase();
    
    // Handle commands with or without speed (e.g., "OPEN" or "OPEN:7")
    if (input.startsWith("OPEN")) {
      thumb.write(0);
      Serial.println("ACK:OPEN");
    } 
    else if (input.startsWith("CLOSE")) {
      thumb.write(180);
      Serial.println("ACK:CLOSE");
    }
    else if (input.startsWith("RELAX")) {
      thumb.write(90);
      Serial.println("ACK:RELAX");
    }
  }
}
