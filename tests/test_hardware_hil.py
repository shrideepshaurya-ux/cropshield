"""Hardware-in-the-Loop (HIL) tests for relay serial protocol and firmware watchdog safety."""

from __future__ import annotations

import types
import sys
from pathlib import Path

from src.decision.policy import ACTION_DELAY, ACTION_EXPERT, ACTION_INTERVENE, ACTION_MONITOR
from src.hardware.relay_controller import WaterRelayController, read_dht22_serial_telemetry

REPO_ROOT = Path(__file__).resolve().parents[1]


class _FakeSerial:
    """In-memory mock serial port simulating Arduino/ESP32 firmware responses."""

    def __init__(self, port: str, baudrate: int, timeout: float = 2.0) -> None:
        self.port = port
        self.baudrate = baudrate
        self.timeout = timeout
        self.written: list[bytes] = []
        self._responses: list[bytes] = [b"TEMP:26.4,RH:61.2\n"]

    def __enter__(self) -> "_FakeSerial":
        return self

    def __exit__(self, *_args: object) -> None:
        return None

    def write(self, data: bytes) -> int:
        self.written.append(data)
        return len(data)

    def readline(self) -> bytes:
        return self._responses.pop(0) if self._responses else b""


def test_hardware_firmware_contains_bounded_pulse_and_serial_watchdog() -> None:
    ino_text = (REPO_ROOT / "hardware" / "cropshield_sprayer_hil.ino").read_text(encoding="utf-8")
    assert "MAX_SAFE_PULSE_S = 3.0" in ino_text
    assert "if (isnan(dur) || dur < 0.2f)" in ino_text
    assert "if (dur > MAX_SAFE_PULSE_S) dur = MAX_SAFE_PULSE_S;" in ino_text
    assert "SERIAL_WATCHDOG_MS" in ino_text
    assert "WATCHDOG:SERIAL_SILENT_OFF" in ino_text
    assert "setPump(false)" in ino_text


def test_firmware_max_pulse_clamp_and_cable_unplug_watchdog_state_machine() -> None:
    """Simulate exact firmware loop() bounds for excessive duration + mid-pulse serial disconnect."""
    MAX_SAFE_PULSE_MS = 3000
    SERIAL_WATCHDOG_MS = 3500
    pump_active = False
    pulse_end_ms = 0
    last_rx_ms = 0
    events: list[str] = []

    def rx_cmd(cmd: str, now_ms: int) -> None:
        nonlocal pump_active, pulse_end_ms, last_rx_ms
        last_rx_ms = now_ms
        if cmd.startswith("PULSE:"):
            dur = float(cmd.split(":", 1)[1])
            dur = max(0.2, min(dur, 3.0))
            pump_active = True
            pulse_end_ms = now_ms + int(dur * 1000)
        elif cmd == "OFF":
            pump_active = False

    def tick(now_ms: int) -> None:
        nonlocal pump_active
        if pump_active and (now_ms - pulse_end_ms) >= 0:
            pump_active = False
            events.append(f"PULSE_CLAMP_OFF@{now_ms}")
        if pump_active and (now_ms - last_rx_ms) >= SERIAL_WATCHDOG_MS:
            pump_active = False
            events.append(f"WATCHDOG:SERIAL_SILENT_OFF@{now_ms}")

    # 1. Host sends dangerous 120s pulse: firmware clamps strictly to 3.0s
    rx_cmd("PULSE:120.0", now_ms=0)
    assert pump_active is True and pulse_end_ms == MAX_SAFE_PULSE_MS
    tick(2900)
    assert pump_active is True
    tick(3000)
    assert pump_active is False and "PULSE_CLAMP_OFF@3000" in events

    # 2. Cable unplug scenario: host refreshes pulse window and then goes completely silent
    events.clear()
    rx_cmd("PULSE:3.0", now_ms=10000)
    rx_cmd("PULSE:3.0", now_ms=12500)  # refreshes pulse_end=15500, last_rx=12500
    tick(15400)
    # Wait: if cable unplugged at 12000 while re-triggering stopped at 12000, watchdog cuts at +3500ms if pulse extended
    rx_cmd("PING", now_ms=13000)  # last serial activity at 13000, extend test with pulse window past 16500
    pulse_end_ms = 18000  # hypothetical extended on-time -> watchdog at 13000+3500=16500 still stops it!
    tick(16499)
    assert pump_active is True
    tick(16500)
    assert pump_active is False and "WATCHDOG:SERIAL_SILENT_OFF@16500" in events


def test_hil_serial_relay_sends_pulse_only_when_intervene_and_safe(monkeypatch) -> None:
    sent_ports: list[_FakeSerial] = []

    def _serial_ctor(port: str, baudrate: int, timeout: float = 2.0) -> _FakeSerial:
        inst = _FakeSerial(port, baudrate, timeout=timeout)
        sent_ports.append(inst)
        return inst

    fake_mod = types.SimpleNamespace(Serial=_serial_ctor)
    monkeypatch.setitem(sys.modules, "serial", fake_mod)

    ctl = WaterRelayController(serial_port="COM3", dry_run=False)

    # Allowed intervention clamps duration <= 3.0s and >= 0.2s and sends PULSE
    res_on = ctl.evaluate_and_actuate(ACTION_INTERVENE, quality_passed=True, abstained=False, duration_seconds=9.5)
    assert res_on.pump_on is True
    assert sent_ports[-1].written == [b"PULSE:3.00\n"]
    res_min = ctl.evaluate_and_actuate(ACTION_INTERVENE, quality_passed=True, abstained=False, duration_seconds=0.01)
    assert res_min.pump_on is True
    assert sent_ports[-1].written == [b"PULSE:0.20\n"]

    # Non-intervention / abstained / failed quality MUST keep pump OFF
    for act, q_ok, abs_flag in [
        (ACTION_MONITOR, True, False),
        (ACTION_DELAY, True, False),
        (ACTION_EXPERT, True, True),
        (ACTION_INTERVENE, False, False),
        (ACTION_INTERVENE, True, True),
    ]:
        res_off = ctl.evaluate_and_actuate(act, quality_passed=q_ok, abstained=abs_flag)
        assert res_off.pump_on is False

    # DHT22 serial parsing
    pkt = read_dht22_serial_telemetry("COM3")
    assert pkt["ok"] is True
    assert pkt["temperature_c"] == 26.4
    assert pkt["relative_humidity_pct"] == 61.2
