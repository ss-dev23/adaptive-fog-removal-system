"""Real-time camera and video dehazing loop with alerts, CSV logger, and tuning.

Runs a three-thread architecture (capture, process, display) connected by
one-frame drop-oldest queues so stale frames are always discarded and the
latest frame is processed with minimal latency.

Integrated components:
- ``alert.AlertManager`` with 2s hold timer, V<45 / V>55 hysteresis, red
  warning banner (``"DENSE FOG - REDUCE SPEED, USE FOG LAMPS"``), and safe
  disabled-by-default GPIO hook.
- ``TelemetryLogger`` writing CSV rows with timestamp, F, V, severity, FPS,
  and per-stage latency (capture, detect, dehaze, enhance, display).
- ``TuningPanel`` using OpenCV trackbars for omega, t0, CLAHE clip, gamma,
  FOG_ON, and FOG_OFF, plus a clickable SAVE button writing ``config.json``.
"""

import argparse
from collections import deque
import csv
from datetime import datetime, timezone
import json
from pathlib import Path
import queue
import threading
import time
from typing import Deque, Dict, Optional, Tuple, Union

import cv2
import numpy as np

import alert
import config
import dehaze
import enhancer
import pipeline


def detect_compute_backend() -> str:
    """Detect fastest available OpenCV backend: cuda, opencl, or cpu."""
    try:
        if hasattr(cv2, "cuda") and cv2.cuda.getCudaEnabledDeviceCount() > 0:
            return "cuda"
    except Exception:
        pass
    try:
        if hasattr(cv2, "ocl") and cv2.ocl.haveOpenCL():
            cv2.ocl.setUseOpenCL(True)
            if cv2.ocl.useOpenCL():
                return "opencl"
    except Exception:
        pass
    return "cpu"


def resize_frame(
    frame: np.ndarray, size: Tuple[int, int], backend: str = "cpu"
) -> np.ndarray:
    """Resize a BGR frame using UMat when OpenCL is active, else CPU."""
    if frame.shape[1] == size[0] and frame.shape[0] == size[1]:
        return frame
    if backend == "opencl" and hasattr(cv2, "UMat"):
        try:
            return cv2.resize(cv2.UMat(frame), size, interpolation=cv2.INTER_AREA).get()
        except Exception:
            pass
    return cv2.resize(frame, size, interpolation=cv2.INTER_AREA)


class LatestFrameSlot:
    """Thread-safe one-frame queue that drops stale frames on overflow."""

    def __init__(self) -> None:
        self._queue: "queue.Queue[object]" = queue.Queue(maxsize=1)
        self._lock = threading.Lock()
        self.dropped: int = 0

    def put_latest(self, item: object) -> None:
        with self._lock:
            if self._queue.full():
                try:
                    self._queue.get_nowait()
                    self.dropped += 1
                except queue.Empty:
                    pass
            try:
                self._queue.put_nowait(item)
            except queue.Full:
                self.dropped += 1

    def get(self, timeout: float = 0.2) -> Optional[object]:
        try:
            return self._queue.get(timeout=timeout)
        except queue.Empty:
            return None


class AdaptiveQualityController:
    """Adjusts processing scale and pass count to hold target FPS."""

    def __init__(
        self,
        fps_low: float = config.LIVE_FPS_LOW,
        fps_high: float = config.LIVE_FPS_HIGH,
        cooldown_sec: float = config.LIVE_QUALITY_COOLDOWN_SEC,
        scale_steps: Tuple[float, ...] = config.LIVE_SCALE_STEPS,
    ) -> None:
        self.fps_low = float(fps_low)
        self.fps_high = float(fps_high)
        self.cooldown_sec = float(cooldown_sec)
        self.scale_steps = tuple(scale_steps)
        self._scale_idx: int = len(self.scale_steps) - 1
        self._max_passes: int = 2
        self._last_change: float = 0.0

    @property
    def scale(self) -> float:
        return self.scale_steps[self._scale_idx]

    @property
    def max_passes(self) -> int:
        return self._max_passes

    def update(self, fps: float, now: Optional[float] = None) -> Tuple[float, int]:
        ts = time.monotonic() if now is None else now
        if fps <= 0.0 or (ts - self._last_change) < self.cooldown_sec:
            return self.scale, self.max_passes

        changed = False
        if fps < self.fps_low:
            if self._max_passes > 1:
                self._max_passes = 1
                changed = True
            elif self._scale_idx > 0:
                self._scale_idx -= 1
                changed = True
        elif fps > self.fps_high:
            if self._scale_idx < len(self.scale_steps) - 1:
                self._scale_idx += 1
                changed = True
            elif self._max_passes < 2:
                self._max_passes = 2
                changed = True

        if changed:
            self._last_change = ts
        return self.scale, self.max_passes


class TelemetryLogger:
    """CSV telemetry logger recording fog metrics, FPS, and per-stage latency."""

    FIELDNAMES = [
        "timestamp",
        "F",
        "V",
        "severity",
        "FPS",
        "capture_ms",
        "detect_ms",
        "dehaze_ms",
        "enhance_ms",
        "display_ms",
    ]

    def __init__(self, path: Union[str, Path]) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._file = self.path.open("w", newline="", encoding="utf-8")
        self._writer = csv.DictWriter(self._file, fieldnames=self.FIELDNAMES)
        self._writer.writeheader()
        self._file.flush()
        self.row_count: int = 0

    def log(
        self,
        fog_score: float,
        visibility: float,
        severity: str,
        fps: float,
        capture_ms: float,
        detect_ms: float,
        dehaze_ms: float,
        enhance_ms: float,
        display_ms: float,
        timestamp: Optional[str] = None,
    ) -> None:
        ts = (
            datetime.now(timezone.utc).isoformat(timespec="milliseconds")
            if timestamp is None
            else timestamp
        )
        self._writer.writerow(
            {
                "timestamp": ts,
                "F": round(float(fog_score), 4),
                "V": round(float(visibility), 2),
                "severity": str(severity),
                "FPS": round(float(fps), 2),
                "capture_ms": round(float(capture_ms), 2),
                "detect_ms": round(float(detect_ms), 2),
                "dehaze_ms": round(float(dehaze_ms), 2),
                "enhance_ms": round(float(enhance_ms), 2),
                "display_ms": round(float(display_ms), 2),
            }
        )
        self.row_count += 1
        if self.row_count % 15 == 0:
            self._file.flush()

    def close(self) -> None:
        try:
            self._file.flush()
            self._file.close()
        except Exception:
            pass


class TuningPanel:
    """OpenCV trackbar panel for live parameter tuning and config.json export."""

    WINDOW_NAME = "Fog Removal Tuning"
    BUTTON_RECT = (20, 62, 220, 102)  # x1, y1, x2, y2

    def __init__(
        self,
        pipe: pipeline.Pipeline,
        config_path: Union[str, Path] = "config.json",
    ) -> None:
        self.pipeline = pipe
        self.config_path = Path(config_path)
        self.is_open: bool = False
        self._last_values: Optional[Dict[str, float]] = None
        self._saved_banner_until: float = 0.0

    def get_current_values(self) -> Dict[str, float]:
        """Return active tuned parameters from detector, dehazer, and enhancer."""
        return {
            "omega": round(float(self.pipeline.dehazer.omega_map.get("dense", config.OMEGA["dense"])), 3),
            "t0": round(float(self.pipeline.dehazer.t0_map.get("dense", config.T0["dense"])), 3),
            "clahe_clip": round(float(self.pipeline.enhancer.clahe_clip.get("dense", config.CLAHE_CLIP["dense"])), 2),
            "gamma": round(float(self.pipeline.enhancer.gamma_day_fog), 2),
            "fog_on": round(float(self.pipeline.detector.fog_on), 2),
            "fog_off": round(float(self.pipeline.detector.fog_off), 2),
        }

    def save_config(self) -> Path:
        """Persist current tuned parameters to ``config.json``."""
        values = self.get_current_values()
        self.config_path.parent.mkdir(parents=True, exist_ok=True)
        self.config_path.write_text(json.dumps(values, indent=2), encoding="utf-8")
        self._saved_banner_until = time.monotonic() + 2.0
        return self.config_path

    def apply_values(self, values: Dict[str, float]) -> None:
        """Apply validated tuned values to detector, dehazer, and enhancer."""
        omega = float(np.clip(values["omega"], 0.40, 1.00))
        t0 = float(np.clip(values["t0"], 0.01, 0.50))
        clahe_clip = float(np.clip(values["clahe_clip"], 1.0, 8.0))
        gamma = float(np.clip(values["gamma"], 0.50, 2.50))
        fog_on = float(np.clip(values["fog_on"], 0.10, 0.90))
        fog_off = float(np.clip(values["fog_off"], 0.05, max(0.05, fog_on - 0.05)))

        # Scale omega/t0 across tiers relative to dense slider while keeping ordering
        self.pipeline.dehazer.omega_map["dense"] = omega
        self.pipeline.dehazer.omega_map["moderate"] = max(0.40, omega - 0.05)
        self.pipeline.dehazer.omega_map["light"] = max(0.40, omega - 0.10)

        self.pipeline.dehazer.t0_map["dense"] = t0
        self.pipeline.dehazer.t0_map["moderate"] = max(0.01, t0 - 0.05)
        self.pipeline.dehazer.t0_map["light"] = max(0.01, t0 - 0.05)

        if abs(self.pipeline.enhancer.clahe_clip.get("dense", 4.0) - clahe_clip) > 1e-3:
            self.pipeline.enhancer.clahe_clip["dense"] = clahe_clip
            self.pipeline.enhancer.clahe_clip["moderate"] = max(1.0, clahe_clip - 1.0)
            self.pipeline.enhancer.clahe_clip["light"] = max(1.0, clahe_clip - 2.0)
            self.pipeline.enhancer._clahe_by_tier = {
                tier: cv2.createCLAHE(
                    clipLimit=float(clip),
                    tileGridSize=self.pipeline.enhancer.clahe_tiles,
                )
                for tier, clip in self.pipeline.enhancer.clahe_clip.items()
            }

        if abs(self.pipeline.enhancer.gamma_day_fog - gamma) > 1e-3:
            self.pipeline.enhancer.gamma_day_fog = gamma
            self.pipeline.enhancer._gamma_luts["day_fog"] = enhancer.build_gamma_lut(gamma)

        self.pipeline.detector.fog_on = fog_on
        self.pipeline.detector.fog_off = fog_off

    def _on_mouse(self, event: int, x: int, y: int, _flags: int, _param: object) -> None:
        if event != cv2.EVENT_LBUTTONDOWN:
            return
        x1, y1, x2, y2 = self.BUTTON_RECT
        if x1 <= x <= x2 and y1 <= y <= y2:
            self.save_config()

    def open(self) -> None:
        if self.is_open:
            return
        cur = self.get_current_values()
        cv2.namedWindow(self.WINDOW_NAME)
        cv2.createTrackbar("omega x100", self.WINDOW_NAME, int(round(cur["omega"] * 100)), 100, lambda _v: None)
        cv2.createTrackbar("t0 x100", self.WINDOW_NAME, int(round(cur["t0"] * 100)), 50, lambda _v: None)
        cv2.createTrackbar("CLAHE x10", self.WINDOW_NAME, int(round(cur["clahe_clip"] * 10)), 80, lambda _v: None)
        cv2.createTrackbar("gamma x100", self.WINDOW_NAME, int(round(cur["gamma"] * 100)), 250, lambda _v: None)
        cv2.createTrackbar("FOG_ON x100", self.WINDOW_NAME, int(round(cur["fog_on"] * 100)), 90, lambda _v: None)
        cv2.createTrackbar("FOG_OFF x100", self.WINDOW_NAME, int(round(cur["fog_off"] * 100)), 85, lambda _v: None)
        cv2.setMouseCallback(self.WINDOW_NAME, self._on_mouse)
        self._last_values = cur
        self.is_open = True

    def close(self) -> None:
        if not self.is_open:
            return
        self.is_open = False
        try:
            cv2.destroyWindow(self.WINDOW_NAME)
        except Exception:
            pass

    def toggle(self) -> None:
        if self.is_open:
            self.close()
        else:
            self.open()

    def sync(self) -> None:
        """Read trackbar positions, apply deltas, and render the Save button panel."""
        if not self.is_open:
            return
        try:
            values = {
                "omega": cv2.getTrackbarPos("omega x100", self.WINDOW_NAME) / 100.0,
                "t0": max(1, cv2.getTrackbarPos("t0 x100", self.WINDOW_NAME)) / 100.0,
                "clahe_clip": max(10, cv2.getTrackbarPos("CLAHE x10", self.WINDOW_NAME)) / 10.0,
                "gamma": max(50, cv2.getTrackbarPos("gamma x100", self.WINDOW_NAME)) / 100.0,
                "fog_on": max(10, cv2.getTrackbarPos("FOG_ON x100", self.WINDOW_NAME)) / 100.0,
                "fog_off": max(5, cv2.getTrackbarPos("FOG_OFF x100", self.WINDOW_NAME)) / 100.0,
            }
            if values != self._last_values:
                self.apply_values(values)
                self._last_values = dict(values)

            panel = np.full((126, 360, 3), 24, dtype=np.uint8)
            font = cv2.FONT_HERSHEY_SIMPLEX
            summary = (
                f"omega={values['omega']:.2f}  t0={values['t0']:.2f}  "
                f"clip={values['clahe_clip']:.1f}  g={values['gamma']:.2f}"
            )
            cv2.putText(panel, summary, (16, 28), font, 0.45, (220, 228, 238), 1, cv2.LINE_AA)
            hyst = f"FOG_ON={values['fog_on']:.2f}  FOG_OFF={values['fog_off']:.2f}"
            cv2.putText(panel, hyst, (16, 48), font, 0.45, (180, 194, 210), 1, cv2.LINE_AA)

            x1, y1, x2, y2 = self.BUTTON_RECT
            cv2.rectangle(panel, (x1, y1), (x2, y2), (200, 95, 25), -1)
            cv2.rectangle(panel, (x1, y1), (x2, y2), (245, 248, 252), 1)
            cv2.putText(panel, "SAVE config.json", (x1 + 16, y1 + 26), font, 0.56, (255, 255, 255), 2, cv2.LINE_AA)

            if time.monotonic() < self._saved_banner_until:
                cv2.putText(panel, "Saved!", (x2 + 18, y1 + 26), font, 0.55, (70, 220, 110), 2, cv2.LINE_AA)

            cv2.imshow(self.WINDOW_NAME, panel)
        except Exception:
            pass


def _parse_source(source: Union[str, int]) -> Union[str, int]:
    if isinstance(source, int):
        return source
    text = str(source).strip()
    return int(text) if text.isdigit() else text


def _build_fault_frame(size: Tuple[int, int] = config.FRAME_SIZE, msg: str = "CAMERA FAULT") -> np.ndarray:
    width, height = size
    canvas = np.zeros((height, width, 3), dtype=np.uint8)
    font = cv2.FONT_HERSHEY_SIMPLEX
    scale = 1.4
    thickness = 3
    (tw, th), _ = cv2.getTextSize(msg, font, scale, thickness)
    x = max(12, (width - tw) // 2)
    y = max(th + 12, (height + th) // 2)
    cv2.putText(canvas, msg, (x, y), font, scale, (40, 40, 235), thickness, cv2.LINE_AA)
    sub = "Retrying camera every 2s..."
    (sw, _), _ = cv2.getTextSize(sub, font, 0.6, 1)
    cv2.putText(canvas, sub, (max(12, (width - sw) // 2), y + 36), font, 0.6, (180, 180, 180), 1, cv2.LINE_AA)
    return canvas


def _visibility_color(visibility: float) -> Tuple[int, int, int]:
    """Return BGR color: green >= 60, orange 45..60, red < 45."""
    if visibility >= config.LIVE_VIS_GREEN_MIN:
        return (40, 190, 60)
    if visibility >= config.WARN_V_ON:
        return (0, 165, 255)
    return (35, 35, 235)


class LiveRunner:
    """Three-thread real-time dehazing runner with alerts, logging, and tuning."""

    def __init__(
        self,
        source: Union[str, int] = 0,
        mode: str = "demo",
        save_path: Optional[str] = None,
        log_path: Optional[str] = None,
        config_path: str = "config.json",
        enable_tuning: bool = False,
        gpio_enabled: bool = False,
        frame_size: Tuple[int, int] = config.FRAME_SIZE,
        target_fps: int = config.TARGET_FPS,
        headless: bool = False,
        loop_video: bool = True,
        a_update_interval: int = config.LIVE_A_UPDATE_INTERVAL,
        retry_sec: float = config.LIVE_CAMERA_RETRY_SEC,
        frame_timeout_sec: float = config.LIVE_FRAME_TIMEOUT_SEC,
    ) -> None:
        self.source = _parse_source(source)
        self.mode = mode if mode in ("demo", "driving") else "demo"
        self.save_path = save_path
        self.log_path = log_path
        self.config_path = config_path
        self.enable_tuning = bool(enable_tuning)
        self.frame_size = tuple(frame_size)
        self.target_fps = int(target_fps)
        self.headless = bool(headless)
        self.loop_video = bool(loop_video)
        self.retry_sec = float(retry_sec)
        self.frame_timeout_sec = float(frame_timeout_sec)

        self.backend = detect_compute_backend()
        self.base_omega = dict(config.OMEGA)
        self.strength_offset: float = 0.0

        dehazer = dehaze.Dehazer(
            a_update_interval=a_update_interval,
            guided_scale=config.GUIDED_SCALE,
        )
        self.pipeline = pipeline.Pipeline(dehazer=dehazer)
        self.alert_manager = alert.AlertManager(gpio_enabled=gpio_enabled)
        self.tuning = TuningPanel(self.pipeline, config_path=config_path)
        self.quality = AdaptiveQualityController()

        self._logger: Optional[TelemetryLogger] = None
        self._capture_slot = LatestFrameSlot()
        self._display_slot = LatestFrameSlot()
        self._stop_event = threading.Event()
        self._state_lock = threading.Lock()

        self._camera_fault: bool = False
        self._last_capture_ts: float = 0.0
        self._recording: bool = False
        self._writer: Optional[cv2.VideoWriter] = None
        self._writer_size: Optional[Tuple[int, int]] = None

        self._latencies_ms: Deque[float] = deque(maxlen=300)
        self._all_latencies_ms: list = []
        self._frame_times: Deque[float] = deque(maxlen=60)
        self.processed_frames: int = 0
        self._start_ts: float = 0.0

    def _adjust_strength(self, delta: float) -> None:
        self.strength_offset = float(np.clip(self.strength_offset + delta, -0.35, 0.15))
        for tier, base in self.base_omega.items():
            self.pipeline.dehazer.omega_map[tier] = float(
                np.clip(base + self.strength_offset, 0.4, 1.0)
            )

    def _apply_quality(self, scale: float, max_passes: int) -> None:
        self.pipeline.dehazer.guided_scale = float(np.clip(0.25 * scale, 0.15, 0.5))
        self.pipeline.dehazer.allow_second_pass = max_passes >= 2

    def _open_capture(self) -> Optional[cv2.VideoCapture]:
        try:
            cap = cv2.VideoCapture(self.source)
            if hasattr(cv2, "CAP_PROP_BUFFERSIZE"):
                cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.frame_size[0])
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.frame_size[1])
            if not cap.isOpened():
                cap.release()
                return None
            return cap
        except Exception:
            return None

    def _capture_loop(self) -> None:
        cap: Optional[cv2.VideoCapture] = None
        is_file = isinstance(self.source, str)
        try:
            while not self._stop_event.is_set():
                try:
                    if cap is None:
                        cap = self._open_capture()
                        if cap is None:
                            with self._state_lock:
                                self._camera_fault = True
                            self._stop_event.wait(self.retry_sec)
                            continue

                    t_cap0 = time.perf_counter()
                    ok, frame = cap.read()
                    if not ok or frame is None:
                        if is_file and self.loop_video:
                            cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                            ok, frame = cap.read()
                        if not ok or frame is None:
                            cap.release()
                            cap = None
                            with self._state_lock:
                                self._camera_fault = True
                            self._stop_event.wait(self.retry_sec)
                            continue

                    resized = resize_frame(frame, self.frame_size, backend=self.backend)
                    capture_ms = (time.perf_counter() - t_cap0) * 1000.0
                    ts = time.monotonic()
                    with self._state_lock:
                        self._camera_fault = False
                        self._last_capture_ts = ts
                    self._capture_slot.put_latest((ts, capture_ms, resized))
                except Exception:
                    if cap is not None:
                        try:
                            cap.release()
                        except Exception:
                            pass
                        cap = None
                    with self._state_lock:
                        self._camera_fault = True
                    self._stop_event.wait(self.retry_sec)
        finally:
            if cap is not None:
                try:
                    cap.release()
                except Exception:
                    pass

    def _current_fps(self) -> float:
        if len(self._frame_times) < 2:
            return 0.0
        span = self._frame_times[-1] - self._frame_times[0]
        if span <= 1e-6:
            return 0.0
        return (len(self._frame_times) - 1) / span

    def _process_loop(self) -> None:
        while not self._stop_event.is_set():
            packet = self._capture_slot.get(timeout=0.1)
            if packet is None:
                continue
            try:
                capture_ts, capture_ms, frame = packet  # type: ignore[misc]
                t0 = time.perf_counter()

                fps_now = self._current_fps()
                scale, passes = self.quality.update(fps_now)
                self._apply_quality(scale, passes)

                if scale < 0.99:
                    pw = max(64, int(round(self.frame_size[0] * scale)))
                    ph = max(48, int(round(self.frame_size[1] * scale)))
                    proc_in = resize_frame(frame, (pw, ph), backend=self.backend)
                    proc_out, f_score, vis, sev, flags = self.pipeline.process(proc_in)
                    enhanced = resize_frame(proc_out, self.frame_size, backend=self.backend)
                else:
                    enhanced, f_score, vis, sev, flags = self.pipeline.process(frame)

                latency_ms = (time.perf_counter() - t0) * 1000.0
                now_mono = time.monotonic()
                alert_active = self.alert_manager.update(vis, sev, now=now_mono)

                self._latencies_ms.append(latency_ms)
                self._all_latencies_ms.append(latency_ms)
                self._frame_times.append(now_mono)
                self.processed_frames += 1

                stage_ms = flags.get("stage_ms", {}) if isinstance(flags, dict) else {}
                metrics = {
                    "fps": self._current_fps(),
                    "latency_ms": latency_ms,
                    "F": f_score,
                    "V": vis,
                    "severity": sev,
                    "state": str(flags.get("state", "OFF")),
                    "scene_flag": str(flags.get("scene_flag", "normal")),
                    "scale": scale,
                    "passes": passes,
                    "alert_active": alert_active,
                    "capture_ts": capture_ts,
                    "capture_ms": float(capture_ms),
                    "detect_ms": float(stage_ms.get("detect", 0.0)),
                    "dehaze_ms": float(stage_ms.get("dehaze", 0.0)),
                    "enhance_ms": float(stage_ms.get("enhance", 0.0)),
                }
                self._display_slot.put_latest((frame, enhanced, metrics))
            except Exception:
                continue

    def _draw_overlay(
        self,
        before: np.ndarray,
        after: np.ndarray,
        metrics: Dict[str, object],
    ) -> np.ndarray:
        font = cv2.FONT_HERSHEY_SIMPLEX
        fps = float(metrics["fps"])
        lat = float(metrics["latency_ms"])
        f_val = float(metrics["F"])
        v_val = float(metrics["V"])
        sev = str(metrics["severity"])
        state = str(metrics["state"])

        if self.mode == "demo":
            b_view = before.copy()
            a_view = after.copy()
            cv2.putText(b_view, "BEFORE", (14, 30), font, 0.8, (255, 255, 255), 2, cv2.LINE_AA)
            cv2.putText(a_view, "AFTER", (14, 30), font, 0.8, (255, 255, 255), 2, cv2.LINE_AA)
            canvas = np.hstack([b_view, a_view])
        else:
            canvas = after.copy()
            v_color = _visibility_color(v_val)
            bar_w = min(220, canvas.shape[1] - 24)
            y_top = 66 if metrics.get("alert_active") else 12
            cv2.rectangle(canvas, (12, y_top), (12 + bar_w, y_top + 56), (20, 20, 20), -1)
            cv2.rectangle(canvas, (12, y_top), (12 + bar_w, y_top + 56), v_color, 3)
            cv2.putText(
                canvas,
                f"VIS {v_val:5.1f}",
                (24, y_top + 40),
                font,
                1.05,
                v_color,
                3,
                cv2.LINE_AA,
            )

        # Draw red warning banner when visibility alert is raised
        if metrics.get("alert_active"):
            self.alert_manager.draw_banner(canvas, severity=sev)

        hud_line1 = (
            f"FPS:{fps:5.1f}  LAT:{lat:5.1f}ms  F:{f_val:.2f}  V:{v_val:5.1f}  "
            f"SEV:{sev}  FOG:{state}"
        )
        hud_line2 = (
            f"MODE:{self.mode.upper()}  BACKEND:{self.backend.upper()}  "
            f"SCALE:{float(metrics['scale']):.2f}  PASS:{int(metrics['passes'])}  "
            f"STR:{self.strength_offset:+.2f}"
            + ("  [REC]" if self._recording else "")
        )
        y_base = canvas.shape[0] - 14
        cv2.rectangle(canvas, (0, y_base - 46), (canvas.shape[1], canvas.shape[0]), (16, 18, 22), -1)
        cv2.putText(canvas, hud_line1, (12, y_base - 22), font, 0.52, (240, 244, 248), 1, cv2.LINE_AA)
        cv2.putText(canvas, hud_line2, (12, y_base), font, 0.48, (185, 198, 212), 1, cv2.LINE_AA)
        return canvas

    def _toggle_recording(self, frame_shape: Tuple[int, ...]) -> None:
        if self._recording:
            self._recording = False
            if self._writer is not None:
                self._writer.release()
                self._writer = None
            self._writer_size = None
            return

        target = self.save_path or f"outputs/live_{int(time.time())}.mp4"
        out_path = Path(target)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        h, w = frame_shape[:2]
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        self._writer = cv2.VideoWriter(str(out_path), fourcc, float(self.target_fps), (w, h))
        self._recording = self._writer.isOpened()
        self._writer_size = (w, h) if self._recording else None

    def _save_snapshot(self, frame: np.ndarray) -> None:
        out_dir = Path("outputs")
        out_dir.mkdir(parents=True, exist_ok=True)
        snap = out_dir / f"snapshot_{int(time.time())}.png"
        cv2.imwrite(str(snap), frame)

    def get_stats(self) -> Dict[str, float]:
        elapsed = max(time.monotonic() - self._start_ts, 1e-6) if self._start_ts > 0 else 1e-6
        avg_fps = self.processed_frames / elapsed
        if self._all_latencies_ms:
            sorted_lat = sorted(self._all_latencies_ms)
            idx95 = min(len(sorted_lat) - 1, int(round(0.95 * (len(sorted_lat) - 1))))
            p95_lat = float(sorted_lat[idx95])
        else:
            p95_lat = 0.0
        dropped = self._capture_slot.dropped + self._display_slot.dropped
        return {
            "processed_frames": float(self.processed_frames),
            "elapsed_sec": float(elapsed),
            "avg_fps": float(avg_fps),
            "p95_latency_ms": p95_lat,
            "dropped_frames": float(dropped),
        }

    def run(self, duration_sec: Optional[float] = None) -> Dict[str, float]:
        """Start capture/process threads and run the display loop."""
        self._stop_event.clear()
        self._start_ts = time.monotonic()

        if self.log_path:
            self._logger = TelemetryLogger(self.log_path)

        if self.enable_tuning and not self.headless:
            self.tuning.open()

        cap_thread = threading.Thread(target=self._capture_loop, name="capture", daemon=True)
        proc_thread = threading.Thread(target=self._process_loop, name="process", daemon=True)
        cap_thread.start()
        proc_thread.start()

        last_canvas: Optional[np.ndarray] = None
        auto_record_started = False
        window_name = "Adaptive Fog Removal"

        try:
            while not self._stop_event.is_set():
                if duration_sec is not None and (time.monotonic() - self._start_ts) >= duration_sec:
                    break

                try:
                    with self._state_lock:
                        fault = self._camera_fault
                        last_cap = self._last_capture_ts

                    stale = (last_cap > 0.0) and ((time.monotonic() - last_cap) > self.frame_timeout_sec)
                    if fault or stale:
                        canvas = _build_fault_frame(self.frame_size)
                        last_canvas = canvas
                        display_ms = 0.0
                    else:
                        item = self._display_slot.get(timeout=0.1)
                        if item is not None:
                            t_disp0 = time.perf_counter()
                            before, after, metrics = item  # type: ignore[misc]
                            canvas = self._draw_overlay(before, after, metrics)
                            last_canvas = canvas
                            if self.save_path and not auto_record_started:
                                self._toggle_recording(canvas.shape)
                                auto_record_started = True
                            if self._recording and self._writer is not None:
                                rec_frame = canvas
                                if self._writer_size is not None and (
                                    canvas.shape[1] != self._writer_size[0]
                                    or canvas.shape[0] != self._writer_size[1]
                                ):
                                    rec_frame = cv2.resize(
                                        canvas, self._writer_size, interpolation=cv2.INTER_AREA
                                    )
                                self._writer.write(rec_frame)
                            if not self.headless:
                                cv2.imshow(window_name, canvas)
                            display_ms = (time.perf_counter() - t_disp0) * 1000.0
                            if self._logger is not None:
                                self._logger.log(
                                    fog_score=float(metrics["F"]),
                                    visibility=float(metrics["V"]),
                                    severity=str(metrics["severity"]),
                                    fps=float(metrics["fps"]),
                                    capture_ms=float(metrics["capture_ms"]),
                                    detect_ms=float(metrics["detect_ms"]),
                                    dehaze_ms=float(metrics["dehaze_ms"]),
                                    enhance_ms=float(metrics["enhance_ms"]),
                                    display_ms=display_ms,
                                )
                        else:
                            canvas = None

                    if not self.headless:
                        self.tuning.sync()
                        key = cv2.waitKey(1) & 0xFF
                        if key == ord("q"):
                            break
                        if key == ord("m"):
                            self.mode = "driving" if self.mode == "demo" else "demo"
                        elif key == ord("s") and last_canvas is not None:
                            self._save_snapshot(last_canvas)
                        elif key == ord("r") and last_canvas is not None:
                            self._toggle_recording(last_canvas.shape)
                        elif key == ord("t"):
                            self.tuning.toggle()
                        elif key == ord("c"):
                            self.tuning.save_config()
                        elif key in (ord("+"), ord("=")):
                            self._adjust_strength(config.LIVE_STRENGTH_STEP)
                        elif key in (ord("-"), ord("_")):
                            self._adjust_strength(-config.LIVE_STRENGTH_STEP)
                except Exception:
                    continue
        finally:
            self._stop_event.set()
            cap_thread.join(timeout=2.0)
            proc_thread.join(timeout=2.0)
            self.tuning.close()
            self.alert_manager.cleanup()
            if self._logger is not None:
                self._logger.close()
                self._logger = None
            if self._writer is not None:
                self._writer.release()
                self._writer = None
            if not self.headless:
                try:
                    cv2.destroyAllWindows()
                except Exception:
                    pass

        return self.get_stats()


def main() -> None:
    parser = argparse.ArgumentParser(description="Real-time adaptive fog removal live loop.")
    parser.add_argument("--source", default="0", help="Camera index (e.g. 0) or video file path.")
    parser.add_argument("--mode", choices=["demo", "driving"], default="demo", help="Display mode.")
    parser.add_argument("--save", default=None, help="Optional output video file path to record.")
    parser.add_argument(
        "--log",
        default=f"outputs/telemetry_{int(time.time())}.csv",
        help="CSV telemetry output path.",
    )
    parser.add_argument("--config-out", default="config.json", help="Path where tuned values are saved.")
    parser.add_argument("--tune", action="store_true", help="Open live OpenCV trackbar tuning panel.")
    parser.add_argument("--gpio", action="store_true", help="Enable optional buzzer/LED GPIO alerts.")
    args = parser.parse_args()

    runner = LiveRunner(
        source=args.source,
        mode=args.mode,
        save_path=args.save,
        log_path=args.log,
        config_path=args.config_out,
        enable_tuning=args.tune,
        gpio_enabled=args.gpio,
    )
    stats = runner.run()
    print(
        f"Stopped. avg_fps={stats['avg_fps']:.2f} "
        f"p95_latency_ms={stats['p95_latency_ms']:.2f} "
        f"dropped_frames={int(stats['dropped_frames'])}"
    )


if __name__ == "__main__":
    main()
