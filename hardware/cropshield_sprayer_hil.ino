/*
 * CropShield Water-Only Hardware-in-the-Loop (HIL) Actuator & DHT22 Firmware
 * Target: Arduino Uno / Nano / ESP32 (9600 baud USB Serial)
 *
 * Commands from CropShield Python dashboard (src/hardware/relay_controller.py):
 *   PULSE:<sec>\n   -> Activates water-only mist relay for min(max(sec, 0.2), 3.0) seconds
 *   OFF\n           -> Forces relay OFF immediately (safe interlock state)
 *   READ_DHT\n      -> Replies with live TEMP:<C>,RH:<%> packet
 *
 * SAFETY GUARANTEE: Tank must contain clean WATER ONLY for demonstration.
 */

#include <Arduino.h>
#include <DHT.h>

#define RELAY_PIN        7     // Active-HIGH relay IN pin (or invert if active-LOW module)
#define LED_SAFE_GREEN   8     // System idle / safe off
#define LED_WARN_AMBER   9     // Abstained / weather delay hold
#define LED_PULSE_RED    10    // Active water mist pulse
#define DHT_PIN          2
#define DHT_TYPE         DHT22

const float MAX_SAFE_PULSE_S = 3.0;
const unsigned long SERIAL_WATCHDOG_MS = 3500UL;
DHT dht(DHT_PIN, DHT_TYPE);

String rxBuffer = "";
bool pumpActive = false;
unsigned long pulseEndMillis = 0;
unsigned long lastSerialActivityMillis = 0;

void setPump(bool on) {
  pumpActive = on;
  digitalWrite(RELAY_PIN, on ? HIGH : LOW);
  digitalWrite(LED_PULSE_RED, on ? HIGH : LOW);
  digitalWrite(LED_SAFE_GREEN, on ? LOW : HIGH);
}

void handleCommand(String cmd) {
  cmd.trim();
  lastSerialActivityMillis = millis();
  if (cmd.startsWith("PULSE:")) {
    float dur = cmd.substring(6).toFloat();
    if (isnan(dur) || dur < 0.2f) dur = 0.2f;
    if (dur > MAX_SAFE_PULSE_S) dur = MAX_SAFE_PULSE_S;
    digitalWrite(LED_WARN_AMBER, LOW);
    setPump(true);
    pulseEndMillis = millis() + (unsigned long)(dur * 1000.0f);
    Serial.print("ACK:PULSE:");
    Serial.println(dur, 2);
  } else if (cmd == "OFF") {
    setPump(false);
    digitalWrite(LED_WARN_AMBER, HIGH);
    Serial.println("ACK:SAFE_OFF");
  } else if (cmd == "PING") {
    Serial.println("ACK:PONG");
  } else if (cmd == "READ_DHT") {
    float t = dht.readTemperature();
    float h = dht.readHumidity();
    if (isnan(t) || isnan(h)) {
      Serial.println("ERR:DHT_NAN");
    } else {
      Serial.print("TEMP:");
      Serial.print(t, 1);
      Serial.print(",RH:");
      Serial.println(h, 1);
    }
  }
}

void setup() {
  pinMode(RELAY_PIN, OUTPUT);
  pinMode(LED_SAFE_GREEN, OUTPUT);
  pinMode(LED_WARN_AMBER, OUTPUT);
  pinMode(LED_PULSE_RED, OUTPUT);
  setPump(false);
  digitalWrite(LED_WARN_AMBER, LOW);
  dht.begin();
  Serial.begin(9600);
  lastSerialActivityMillis = millis();
}

void loop() {
  // Dual hardware failsafe watchdog cutoffs: bounded pulse duration AND serial silence timeout
  unsigned long now = millis();
  if (pumpActive && (long)(now - pulseEndMillis) >= 0) {
    setPump(false);
  }
  if (pumpActive && (long)(now - lastSerialActivityMillis) >= (long)SERIAL_WATCHDOG_MS) {
    setPump(false);
    digitalWrite(LED_WARN_AMBER, HIGH);
    Serial.println("WATCHDOG:SERIAL_SILENT_OFF");
  }

  while (Serial.available() > 0) {
    char c = (char)Serial.read();
    if (c == '\n') {
      handleCommand(rxBuffer);
      rxBuffer = "";
    } else if (c != '\r') {
      rxBuffer += c;
    }
  }
}
