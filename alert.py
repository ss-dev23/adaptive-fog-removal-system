"""Low-visibility alert state machine, red banner renderer, and GPIO hook.

Implements:
- ``GPIOAlertHook``: optional buzzer/LED GPIO output that is disabled by
  default and fails safely on laptops without GPIO hardware/libraries.
- ``AlertManager``: raises a warning when visibility ``V < 45`` continuously
  for ``2`` seconds and clears it when ``V > 55``. Renders a high-contrast
  red HUD banner (displaying ``"DENSE FOG - REDUCE SPEED, USE FOG LAMPS"``
  for dense fog).
"""

import time
from typing import Optional

import cv2
import numpy as np

import config

DENSE_FOG_MESSAGE = "DENSE FOG - REDUCE SPEED, USE FOG LAMPS"
LOW_VIS_MESSAGE = "LOW VISIBILITY - REDUCE SPEED"


class GPIOAlertHook:
    """Optional buzzer/LED hardware hook, disabled by default."""

    def __init__(
        self,
        enabled: bool = False,
        buzzer_pin: int = 17,
        led_pin: int = 27,
    ) -> None:
        self.requested_enabled = bool(enabled)
        self.buzzer_pin = int(buzzer_pin)
        self.led_pin = int(led_pin)
        self.active: bool = False
        self.available: bool = False
        self._gpio = None

        if not self.requested_enabled:
            return

        try:
            import RPi.GPIO as GPIO  # type: ignore[import-not-found]

            GPIO.setwarnings(False)
            GPIO.setmode(GPIO.BCM)
            GPIO.setup(self.buzzer_pin, GPIO.OUT, initial=GPIO.LOW)
            GPIO.setup(self.led_pin, GPIO.OUT, initial=GPIO.LOW)
            self._gpio = GPIO
            self.available = True
        except Exception:
            # Safe laptop fallback: no crash when GPIO library/hardware is absent
            self._gpio = None
            self.available = False

    def set_active(self, active: bool) -> None:
        """Drive buzzer/LED outputs when enabled and hardware is present."""
        state = bool(active)
        if state == self.active:
            return
        self.active = state
        if not self.available or self._gpio is None:
            return
        try:
            level = self._gpio.HIGH if state else self._gpio.LOW
            self._gpio.output(self.buzzer_pin, level)
            self._gpio.output(self.led_pin, level)
        except Exception:
            pass

    def cleanup(self) -> None:
        """Deactivate outputs and release GPIO pins safely."""
        self.set_active(False)
        if self.available and self._gpio is not None:
            try:
                self._gpio.cleanup([self.buzzer_pin, self.led_pin])
            except Exception:
                pass
        self._gpio = None
        self.available = False


class AlertManager:
    """Stateful low-visibility warning manager with hold timer and hysteresis."""

    def __init__(
        self,
        warn_v_on: float = config.WARN_V_ON,
        warn_v_off: float = config.WARN_V_OFF,
        hold_sec: float = config.WARN_HOLD_SEC,
        gpio_enabled: bool = False,
        buzzer_pin: int = 17,
        led_pin: int = 27,
    ) -> None:
        self.warn_v_on = float(warn_v_on)
        self.warn_v_off = float(warn_v_off)
        self.hold_sec = max(0.0, float(hold_sec))
        self.gpio = GPIOAlertHook(
            enabled=gpio_enabled,
            buzzer_pin=buzzer_pin,
            led_pin=led_pin,
        )

        self._below_since: Optional[float] = None
        self.is_active: bool = False
        self.last_message: str = ""

    def reset(self) -> None:
        """Clear pending hold timer and active alert state."""
        self._below_since = None
        self.is_active = False
        self.last_message = ""
        self.gpio.set_active(False)

    def update(
        self,
        visibility: float,
        severity: str = "moderate",
        now: Optional[float] = None,
    ) -> bool:
        """Update alert state from visibility V (0-100) and return active flag."""
        ts = time.monotonic() if now is None else float(now)
        v_val = float(visibility)

        if not self.is_active:
            if v_val < self.warn_v_on:
                if self._below_since is None:
                    self._below_since = ts
                if (ts - self._below_since) >= self.hold_sec:
                    self.is_active = True
            else:
                self._below_since = None
        else:
            if v_val > self.warn_v_off:
                self.is_active = False
                self._below_since = None

        if self.is_active:
            tier = str(severity).strip().lower()
            self.last_message = DENSE_FOG_MESSAGE if tier == "dense" else LOW_VIS_MESSAGE
        else:
            self.last_message = ""

        self.gpio.set_active(self.is_active)
        return self.is_active

    def draw_banner(
        self,
        frame: np.ndarray,
        severity: Optional[str] = None,
    ) -> np.ndarray:
        """Draw a red warning banner across the top of the frame when active."""
        if not self.is_active:
            return frame

        if severity is not None:
            tier = str(severity).strip().lower()
            message = DENSE_FOG_MESSAGE if tier == "dense" else LOW_VIS_MESSAGE
        else:
            message = self.last_message or LOW_VIS_MESSAGE

        out = frame
        h, w = out.shape[:2]
        banner_h = max(44, min(60, int(h * 0.11)))

        cv2.rectangle(out, (0, 0), (w, banner_h), (24, 24, 210), -1)
        cv2.rectangle(out, (0, banner_h - 3), (w, banner_h), (255, 255, 255), -1)

        font = cv2.FONT_HERSHEY_SIMPLEX
        thickness = 2
        font_scale = 0.72
        (tw, th), _ = cv2.getTextSize(message, font, font_scale, thickness)
        if tw > w - 24:
            font_scale = max(0.42, font_scale * ((w - 24) / max(tw, 1)))
            (tw, th), _ = cv2.getTextSize(message, font, font_scale, thickness)

        x = max(12, (w - tw) // 2)
        y = max(th + 6, (banner_h + th) // 2 - 2)
        cv2.putText(out, message, (x, y), font, font_scale, (255, 255, 255), thickness, cv2.LINE_AA)
        return out

    def cleanup(self) -> None:
        """Release optional GPIO resources cleanly."""
        self.gpio.cleanup()
