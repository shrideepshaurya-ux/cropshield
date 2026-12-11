"""Step 13: Safety-gated water-only relay/pump demonstration controller & serial sensor helper."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from src.decision.policy import ACTION_INTERVENE


@dataclass
class RelayCommandResult:
    """State returned by hardware relay safety interlock."""

    pump_on: bool
    mode: str
    reason: str
    reason_key: str = "relay.safe_off"
    reason_params: dict[str, Any] = field(default_factory=dict)
    liquid_notice_key: str = "relay.liquid_notice"
    liquid_notice: str = "Water-only hardware demo; never dispense active chemicals automatically."


def read_dht22_serial_telemetry(
    serial_port: str,
    baudrate: int = 9600,
    timeout_s: float = 2.0,
) -> dict[str, Any]:
    """Read a live TEMP/RH sensor packet (e.g. 'TEMP:24.8,RH:63.5') from Arduino/ESP32 serial."""
    try:
        import serial  # type: ignore

        with serial.Serial(serial_port, baudrate, timeout=timeout_s) as ser:
            ser.write(b"READ_DHT\n")
            for _ in range(5):
                line = ser.readline().decode("utf-8", errors="ignore").strip()
                if "TEMP:" in line and "RH:" in line:
                    parts = dict(
                        item.split(":", 1)
                        for item in line.split(",")
                        if ":" in item
                    )
                    temp_c = float(parts["TEMP"])
                    rh_pct = float(parts["RH"])
                    return {
                        "ok": True,
                        "source": f"serial_dht22:{serial_port}",
                        "temperature_c": temp_c,
                        "relative_humidity_pct": rh_pct,
                        "raw": line,
                    }
        return {
            "ok": False,
            "error": f"No valid TEMP:/RH: packet received on {serial_port}.",
            "error_key": "relay.dht_no_packet",
            "error_params": {"port": serial_port},
        }
    except Exception as exc:
        err_str = f"{type(exc).__name__}: {exc}"
        return {
            "ok": False,
            "error": err_str,
            "error_key": "relay.dht_error",
            "error_params": {"error": err_str},
        }


class WaterRelayController:
    """Strictly interlocked relay controller; activates ONLY for 'Consider intervention'."""

    def __init__(self, serial_port: str | None = None, baudrate: int = 9600, dry_run: bool = True) -> None:
        self.serial_port = serial_port
        self.baudrate = baudrate
        self.dry_run = dry_run

    def evaluate_and_actuate(
        self,
        action: str,
        quality_passed: bool,
        abstained: bool,
        duration_seconds: float = 1.5,
    ) -> RelayCommandResult:
        """Enable water-only relay ONLY when all safety gates pass and action permits."""
        if not quality_passed:
            return self._safe_off(
                "Safety interlock: quality check failed (pump OFF).",
                reason_key="relay.fail_quality",
            )
        if abstained:
            return self._safe_off(
                "Safety interlock: model abstained / OOD detected (pump OFF).",
                reason_key="relay.fail_abstain",
            )
        if action != ACTION_INTERVENE:
            return self._safe_off(
                f"Safety interlock: action is '{action}' (pump OFF).",
                reason_key="relay.fail_action",
                reason_params={"action": action},
            )

        if self.dry_run or not self.serial_port:
            return RelayCommandResult(
                pump_on=True,
                mode="simulated_dry_run",
                reason=f"Simulated water-only pulse enabled ({duration_seconds:.1f}s) for '{ACTION_INTERVENE}'.",
                reason_key="relay.dry_pulse",
                reason_params={"duration": round(float(duration_seconds), 1)},
            )

        # Optional physical Arduino/ESP32 serial pulse if pyserial is attached
        try:
            import serial  # type: ignore

            safe_dur = min(max(float(duration_seconds), 0.2), 3.0)
            with serial.Serial(self.serial_port, self.baudrate, timeout=2) as ser:
                ser.write(f"PULSE:{safe_dur:.2f}\n".encode("ascii"))
            return RelayCommandResult(
                pump_on=True,
                mode=f"serial:{self.serial_port}",
                reason=f"Sent water-only relay pulse ({safe_dur:.1f}s) over {self.serial_port}.",
                reason_key="relay.serial_pulse",
                reason_params={"duration": round(float(safe_dur), 1), "port": self.serial_port},
            )
        except Exception as exc:
            err_str = f"{type(exc).__name__}: {exc}"
            return RelayCommandResult(
                pump_on=False,
                mode="serial_error_fail_safe",
                reason=f"Serial actuation failed safely (pump OFF): {err_str}",
                reason_key="relay.serial_err",
                reason_params={"error": err_str},
            )

    def _safe_off(
        self,
        reason: str,
        reason_key: str = "relay.safe_off",
        reason_params: dict[str, Any] | None = None,
    ) -> RelayCommandResult:
        if not self.dry_run and self.serial_port:
            try:
                import serial  # type: ignore

                with serial.Serial(self.serial_port, self.baudrate, timeout=1) as ser:
                    ser.write(b"OFF\n")
            except Exception:
                pass
        return RelayCommandResult(
            pump_on=False,
            mode="simulated_dry_run" if self.dry_run else "serial_safe_off",
            reason=reason,
            reason_key=reason_key,
            reason_params=reason_params or {},
        )
