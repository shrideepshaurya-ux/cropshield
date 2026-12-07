"""Step 13: Safety-gated water-only relay/pump demonstration controller."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from src.decision.policy import ACTION_INTERVENE


@dataclass
class RelayCommandResult:
    """State returned by hardware relay safety interlock."""

    pump_on: bool
    mode: str
    reason: str
    liquid_notice: str = "Water-only hardware demo; never dispense active chemicals automatically."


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
            return self._safe_off("Safety interlock: quality check failed (pump OFF).")
        if abstained:
            return self._safe_off("Safety interlock: model abstained / OOD detected (pump OFF).")
        if action != ACTION_INTERVENE:
            return self._safe_off(f"Safety interlock: action is '{action}' (pump OFF).")

        if self.dry_run or not self.serial_port:
            return RelayCommandResult(
                pump_on=True,
                mode="simulated_dry_run",
                reason=f"Simulated water-only pulse enabled ({duration_seconds:.1f}s) for '{ACTION_INTERVENE}'.",
            )

        # Optional physical Arduino/ESP32 serial pulse if pyserial is attached
        try:
            import serial  # type: ignore

            with serial.Serial(self.serial_port, self.baudrate, timeout=2) as ser:
                ser.write(f"PULSE:{duration_seconds:.2f}\n".encode("ascii"))
            return RelayCommandResult(
                pump_on=True,
                mode=f"serial:{self.serial_port}",
                reason=f"Sent water-only relay pulse ({duration_seconds:.1f}s) over {self.serial_port}.",
            )
        except Exception as exc:
            return RelayCommandResult(
                pump_on=False,
                mode="serial_error_fail_safe",
                reason=f"Serial actuation failed safely (pump OFF): {type(exc).__name__}: {exc}",
            )

    def _safe_off(self, reason: str) -> RelayCommandResult:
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
        )
