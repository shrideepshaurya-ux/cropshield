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
    assert "SERIAL_WATCHDOG_MS" in ino_text
    assert "WATCHDOG:SERIAL_SILENT_OFF" in ino_text
    assert "setPump(false)" in ino_text


def test_hil_serial_relay_sends_pulse_only_when_intervene_and_safe(monkeypatch) -> None:
    sent_ports: list[_FakeSerial] = []

    def _serial_ctor(port: str, baudrate: int, timeout: float = 2.0) -> _FakeSerial:
        inst = _FakeSerial(port, baudrate, timeout=timeout)
        sent_ports.append(inst)
        return inst

    fake_mod = types.SimpleNamespace(Serial=_serial_ctor)
    monkeypatch.setitem(sys.modules, "serial", fake_mod)

    ctl = WaterRelayController(serial_port="COM3", dry_run=False)

    # Allowed intervention clamps duration <= 3.0s and sends PULSE
    res_on = ctl.evaluate_and_actuate(ACTION_INTERVENE, quality_passed=True, abstained=False, duration_seconds=9.5)
    assert res_on.pump_on is True
    assert sent_ports[-1].written == [b"PULSE:3.00\n"]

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
