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
- **Bounded Pulse Cutoff (`MAX_SAFE_PULSE_S = 3.0`):** Firmware clamps every `PULSE:<sec>` command (`if (isnan(dur) || dur < 0.2f) dur = 0.2f; if (dur > 3.0f) dur = 3.0f;`) so even if a buggy host sends `PULSE:999.0\n`, `RELAYS` shut `LOW` in `loop()` no later than `3.0s`.
- **Serial Silence Watchdog (`SERIAL_WATCHDOG_MS = 3500`):** Every valid command updates `lastSerialActivityMillis`. If a streaming host drops offline or USB disconnects mid-cycle for `>= 3.5s`, `loop()` forces `setPump(false)`, lights amber `LED_WARN_AMBER`, and prints `WATCHDOG:SERIAL_SILENT_OFF`. Also supports `PING` -> `ACK:PONG`.
- **Software Test:** Verified with mocked serial HIL & timer watchdog state-machine tests in [`tests/test_hardware_hil.py`](../tests/test_hardware_hil.py).

## Physical USB Cable-Unplug Bench Test (Run on Hardware Rig)
> *Note: Software CI has no physical microcontroller attached (`COM ports: []`); run this 30-second bench verification on your physical Arduino/ESP32 rig:*
1. Power the Arduino/ESP32 via an external 5V regulator/battery bank (so the MCU keeps running `loop()` when USB data is unplugged).
2. Send `PULSE:99.0\n` over Serial Monitor -> verify `ACK:PULSE:3.00` and confirm `D10` (Red LED) & relay shut `LOW` automatically at **3.0 s**.
3. Send `PULSE:3.0\n` followed by `PING\n` at `t = 1.5s` (extending activity while repeating `PULSE:3.0\n` or testing extended pump window), then **physically unplug the USB cable**.
4. Confirm `D7` (Relay `IN`) and `D10` drop `LOW` automatically within **<= 3.0s** (pulse timer) / **<= 3.5s** (serial silence watchdog) and `D8` (Green) or `D9` (Amber) restores safe idle state.
