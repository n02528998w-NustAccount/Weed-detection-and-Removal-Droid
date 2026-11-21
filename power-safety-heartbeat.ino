/*
  Weed Droid - Issue #3: Wiring and power switch (Arduino Uno R3)
  Boot-safe outputs and heartbeat.

  Pins (from the project wiring; do not change without team agreement):
    L298N  ENA D5, IN1 D8, IN2 D9, ENB D6, IN3 D10, IN4 D11
    Front  HC-SR04 TRIG D2, ECHO D4 (input, not touched here)
           SG90 servo signal D3
    Heartbeat LED: D13 (the Uno's onboard LED)
  Rear sensor and servo pins are NOT assigned yet (proposed A0 to A2), so this sketch does not touch them.

  Serial: 115200 baud. Sends the line "HB" every 1000 ms; Node-RED's watchdog treats any data as a beat.
*/

const int ENA = 5, IN1 = 8, IN2 = 9, ENB = 6, IN3 = 10, IN4 = 11;
const int TRIG_FRONT = 2, SERVO_FRONT = 3;
const int LED_PIN = 13;
const unsigned long HB_MS = 1000;

unsigned long lastBeat = 0;
bool ledOn = false;

void setup() {
  // 1. Boot-safe FIRST: Uno pins float until pinMode/digitalWrite run,
  //    so drive every output LOW before anything else happens.
  const int outputs[] = {ENA, IN1, IN2, ENB, IN3, IN4, TRIG_FRONT, SERVO_FRONT, LED_PIN};
  for (int i = 0; i < 9; i++) {
    pinMode(outputs[i], OUTPUT);
    digitalWrite(outputs[i], LOW);
  }

  // 2. Then start serial for the heartbeat.
  Serial.begin(115200);
  Serial.println("Droid boot: all outputs OFF");
}

void loop() {
  unsigned long now = millis();
  if (now - lastBeat >= HB_MS) {
    lastBeat = now;
    ledOn = !ledOn;
    digitalWrite(LED_PIN, ledOn ? HIGH : LOW);
    Serial.println("HB");
  }
}
