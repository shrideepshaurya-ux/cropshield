# CropShield Hardware-in-the-Loop (HIL) Demo Rig

## Bill of Materials (~INR 800 - 1,200)
1. Arduino Uno / Nano or ESP32 DevKit (`9600 baud` USB Serial)
2. 1-Channel 5V Optocoupler Relay Module
3. 5V Micro Submersible Water Pump + Silicone Tube + Mist Nozzle
4. DHT22 Temperature & Humidity Sensor Module (with 10k pull-up if bare)
5. Breadboard, jumper wires, 3 indicator LEDs (Green / Amber / Red) + 220-ohm resistors
6. Clean 5V USB power bank / 5V 2A supply for pump

## Wiring Table
| Component Pin | Microcontroller Pin | Purpose |
| :--- | :--- | :--- |
| Relay `IN` | Digital Pin `D7` | Fires water pump strictly on `PULSE:<sec>` |
| `DHT22 DATA` | Digital Pin `D2` | Streams live temperature & RH via `READ_DHT` |
| Green LED | Digital Pin `D8` | Idle safe / pump OFF indicator |
| Amber LED | Digital Pin `D9` | Abstain / OOD / Rain-delay hold indicator |
| Red LED | Digital Pin `D10` | Active water mist pulse indicator |

## Live Stage Demo Steps
1. Flash `hardware/cropshield_sprayer_hil.ino` via Arduino IDE (`DHT sensor library` required).
2. Connect Arduino via USB (note `COM3` or `/dev/ttyUSB0`).
3. Fill reservoir tank strictly with **clean water only**.
4. In CropShield **Advisory & Safety** -> Hardware Relay section, enter the COM port and disable dry-run mode (or test Weather -> Serial DHT22 sensor mode).
5. Hold a clear diseased Tomato Early Blight photo -> relay clicks `ON` and sprays clean water mist for `1.5s`.
6. Hold a blurry hand or unfamiliar Apple/Onion leaf -> OOD/Crop/Quality gate stops actuation cleanly and keeps the relay physically `OFF`.

## Hardware Watchdog & Failsafe Guarantees
- **Bounded Pulse Cutoff (`MAX_SAFE_PULSE_S = 3.0`):** Firmware clamps every `PULSE:<sec>` command to `[0.2, 3.0]` seconds and shuts `RELAY_PIN` `LOW` in `loop()` regardless of host state.
- **Serial Silence Watchdog (`SERIAL_WATCHDOG_MS = 3500`):** If serial communication goes silent for more than `3.5s` (e.g., USB cable unplugged or host crash mid-pulse), firmware automatically switches `setPump(false)` and lights the amber warning LED (`WATCHDOG:SERIAL_SILENT_OFF`). Also supports `PING` -> `ACK:PONG` keepalive checks.
- **Software Test:** Verified with mocked serial HIL tests in `tests/test_hardware_hil.py`.
