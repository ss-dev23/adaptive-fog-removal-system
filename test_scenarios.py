"""Scenario validation suite and 30-minute endurance test.

Validates:
- Clear road: bypassed, no warning raised.
- Tunnel: flagged as tunnel (not fog) and recovers cleanly within 2 seconds.
- Glare: saturated pixel region does not grow after processing.
- Night: flagged with low_confidence=True.

Endurance mode (``--endurance``) runs for 30 minutes by default, logging FPS,
latency, and memory usage to CSV.
"""

import argparse
import csv
from pathlib import Path
import time
import tracemalloc
from typing import Dict, Tuple
import unittest

import cv2
import numpy as np

import alert
import config
import pipeline


def _make_clear_road(size: Tuple[int, int] = config.FRAME_SIZE) -> np.ndarray:
    w, h = size
    img = np.zeros((h, w, 3), dtype=np.uint8)
    horizon = int(h * 0.4)
    img[:horizon, :] = (210, 165, 95)
    img[horizon:, :] = (45, 55, 65)
    # Strong high-contrast textures, vivid road paint, and deep shadows
    for x in range(0, w, 32):
        color = (25, 130, 35) if (x // 32) % 2 == 0 else (35, 70, 160)
        cv2.rectangle(img, (x, horizon - 32), (x + 28, horizon + 10), color, -1)
    for y in range(horizon + 12, h, 24):
        cv2.line(img, (0, y), (w, y), (90, 95, 100), 2)
    cv2.line(img, (int(w * 0.12), h), (int(w * 0.44), horizon), (255, 255, 255), 6)
    cv2.line(img, (int(w * 0.88), h), (int(w * 0.56), horizon), (255, 255, 255), 6)
    cv2.line(img, (w // 2, h), (w // 2, horizon + 10), (0, 210, 255), 5)
    return img


def _make_tunnel_frame(size: Tuple[int, int] = config.FRAME_SIZE) -> np.ndarray:
    w, h = size
    img = np.full((h, w, 3), 38, dtype=np.uint8)
    # Bright tunnel exit occupying > 3% of the lower ROI
    cv2.rectangle(img, (int(w * 0.36), int(h * 0.35)), (int(w * 0.64), int(h * 0.62)), (242, 242, 242), -1)
    # Ceiling lamps
    for x in range(60, w, 140):
        cv2.rectangle(img, (x, int(h * 0.12)), (x + 40, int(h * 0.16)), (245, 245, 245), -1)
    return img


def _make_glare_frame(size: Tuple[int, int] = config.FRAME_SIZE) -> np.ndarray:
    w, h = size
    img = np.full((h, w, 3), 232, dtype=np.uint8)
    cv2.circle(img, (int(w * 0.32), int(h * 0.58)), 34, (255, 255, 255), -1)
    cv2.circle(img, (int(w * 0.68), int(h * 0.58)), 34, (255, 255, 255), -1)
    return img


def _make_night_frame(size: Tuple[int, int] = config.FRAME_SIZE) -> np.ndarray:
    w, h = size
    img = np.full((h, w, 3), 22, dtype=np.uint8)
    cv2.line(img, (int(w * 0.2), h), (int(w * 0.45), int(h * 0.45)), (65, 65, 65), 3)
    cv2.line(img, (int(w * 0.8), h), (int(w * 0.55), int(h * 0.45)), (65, 65, 65), 3)
    return img


class ScenarioTests(unittest.TestCase):
    """Automated scenario checks for clear, tunnel, glare, and night frames."""

    def test_clear_road_bypass_and_no_warning(self) -> None:
        pipe = pipeline.Pipeline()
        alerts = alert.AlertManager(gpio_enabled=False)
        clear = _make_clear_road()

        out, f_score, vis, _sev, flags = pipe.process(clear)
        warn = alerts.update(vis, severity="light", now=0.0)
        warn = alerts.update(vis, severity="light", now=2.5)

        self.assertEqual(flags["state"], "OFF", f"Expected clear road OFF, got F={f_score:.3f}")
        self.assertTrue(flags["bypassed"])
        self.assertTrue(np.array_equal(out, clear))
        self.assertFalse(warn)

    def test_tunnel_not_fog_and_recovery_within_2s(self) -> None:
        pipe = pipeline.Pipeline()
        tunnel = _make_tunnel_frame()
        clear = _make_clear_road()

        _, _, _, _, flags_in = pipe.process(tunnel)
        self.assertEqual(flags_in["scene_flag"], "tunnel")

        # Simulate exiting tunnel at 30 FPS for 2 seconds (60 frames)
        recovered_frame = None
        for idx in range(1, 61):
            _, _, _, _, flags_out = pipe.process(clear)
            if flags_out["scene_flag"] == "normal" and flags_out["state"] == "OFF":
                recovered_frame = idx
                break
        self.assertIsNotNone(recovered_frame, "Pipeline did not recover within 2s after tunnel exit.")
        self.assertLessEqual(recovered_frame, 60)

    def test_glare_saturated_area_does_not_grow(self) -> None:
        pipe = pipeline.Pipeline()
        glare = _make_glare_frame()
        sat_before = int(np.sum(np.max(glare, axis=2) >= 245))

        out, _, _, _, flags = pipe.process(glare)
        sat_after = int(np.sum(np.max(out, axis=2) >= 245))

        self.assertTrue(flags["low_confidence"])
        self.assertLessEqual(sat_after, sat_before)

    def test_night_sets_low_confidence(self) -> None:
        pipe = pipeline.Pipeline()
        night = _make_night_frame()

        _, _, _, _, flags = pipe.process(night)
        self.assertEqual(flags["scene_flag"], "night")
        self.assertTrue(flags["low_confidence"])


def run_endurance(duration_sec: float = 1800.0, log_path: Path = Path("outputs/endurance_log.csv")) -> Dict[str, float]:
    """Run continuous pipeline loop logging FPS and memory usage to CSV."""
    log_path.parent.mkdir(parents=True, exist_ok=True)
    pipe = pipeline.Pipeline()
    frames = [_make_clear_road(), _make_tunnel_frame(), _make_glare_frame(), _make_night_frame()]

    tracemalloc.start()
    start = time.monotonic()
    count = 0
    total_ms_sum = 0.0
    peak_mem_mb = 0.0

    with log_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=["elapsed_sec", "frame", "FPS", "latency_ms", "memory_mb", "peak_memory_mb"])
        writer.writeheader()

        while (time.monotonic() - start) < duration_sec:
            frame = frames[count % len(frames)]
            t0 = time.perf_counter()
            pipe.process(frame)
            lat_ms = (time.perf_counter() - t0) * 1000.0
            total_ms_sum += lat_ms
            count += 1

            elapsed = max(time.monotonic() - start, 1e-6)
            if count % 30 == 0 or elapsed >= duration_sec:
                cur_b, peak_b = tracemalloc.get_traced_memory()
                mem_mb = cur_b / (1024.0 * 1024.0)
                peak_mem_mb = peak_b / (1024.0 * 1024.0)
                fps = count / elapsed
                writer.writerow(
                    {
                        "elapsed_sec": round(elapsed, 2),
                        "frame": count,
                        "FPS": round(fps, 2),
                        "latency_ms": round(lat_ms, 2),
                        "memory_mb": round(mem_mb, 3),
                        "peak_memory_mb": round(peak_mem_mb, 3),
                    }
                )
                fh.flush()

    tracemalloc.stop()
    elapsed_total = max(time.monotonic() - start, 1e-6)
    avg_fps = count / elapsed_total
    avg_lat = total_ms_sum / max(1, count)
    print(
        f"Endurance done: frames={count} elapsed={elapsed_total:.1f}s "
        f"avg_fps={avg_fps:.2f} avg_latency_ms={avg_lat:.2f} peak_mem_mb={peak_mem_mb:.3f}"
    )
    print(f"Saved endurance log to {log_path}")
    return {
        "frames": float(count),
        "elapsed_sec": elapsed_total,
        "avg_fps": avg_fps,
        "avg_latency_ms": avg_lat,
        "peak_memory_mb": peak_mem_mb,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Scenario validation and 30-minute endurance test.")
    parser.add_argument("--endurance", action="store_true", help="Run endurance mode logging FPS and memory.")
    parser.add_argument(
        "--duration",
        type=float,
        default=1800.0,
        help="Endurance duration in seconds (default: 1800 = 30 minutes).",
    )
    parser.add_argument(
        "--log",
        default="outputs/endurance_log.csv",
        help="CSV output path for endurance mode.",
    )
    args = parser.parse_args()

    if args.endurance:
        run_endurance(duration_sec=args.duration, log_path=Path(args.log))
    else:
        suite = unittest.defaultTestLoader.loadTestsFromTestCase(ScenarioTests)
        result = unittest.TextTestRunner(verbosity=2).run(suite)
        if not result.wasSuccessful():
            raise SystemExit(1)


if __name__ == "__main__":
    main()
