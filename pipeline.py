"""End-to-end adaptive fog removal processing pipeline.

Implements ``Pipeline``, connecting ``FogDetector``, ``Dehazer``, and
``Enhancer`` with:
- Bypass passthrough when fog state is ``"OFF"``.
- Severity-adaptive filter chains:
  - ``light``: gamma (>1) + CLAHE (2.0)
  - ``moderate``: DCP + CLAHE (3.0)
  - ``dense``: two-pass DCP + CLAHE (4.0) + denoise + mild sharpen
- Low-light / glare path (CLAHE only) with ``low_confidence`` flag.
- Temporal output blending (alpha ~0.7) with automatic reset on scene cuts.
- Frame-to-frame luminance gain clamping to prevent pulsing.
"""

import argparse
import time
from pathlib import Path
from typing import Dict, Optional, Tuple

import cv2
import numpy as np

import config
import dehaze
import enhancer
import fog_detector


class Pipeline:
    """Real-time adaptive fog removal pipeline returning frame + diagnostics."""

    def __init__(
        self,
        detector: Optional[fog_detector.FogDetector] = None,
        dehazer: Optional[dehaze.Dehazer] = None,
        frame_enhancer: Optional[enhancer.Enhancer] = None,
        blend_alpha: float = config.PIPELINE_BLEND_ALPHA,
        scene_cut_mad: float = config.SCENE_CUT_MAD,
        max_gain_delta: float = config.MAX_GAIN_DELTA,
        use_msr: bool = False,
    ) -> None:
        self.detector = fog_detector.FogDetector() if detector is None else detector
        self.dehazer = dehaze.Dehazer() if dehazer is None else dehazer
        self.enhancer = (
            enhancer.Enhancer(use_msr=use_msr)
            if frame_enhancer is None
            else frame_enhancer
        )
        self.blend_alpha = float(np.clip(blend_alpha, 0.0, 1.0))
        self.scene_cut_mad = float(scene_cut_mad)
        self.max_gain_delta = max(0.0, float(max_gain_delta))
        self.use_msr = bool(use_msr)

        self._prev_input: Optional[np.ndarray] = None
        self._prev_output: Optional[np.ndarray] = None
        self._prev_gain: Optional[float] = None

    def reset(self) -> None:
        """Reset detector, dehazer, and temporal blending/gain history."""
        self.detector.reset()
        self.dehazer.reset()
        self._prev_input = None
        self._prev_output = None
        self._prev_gain = None

    def _detect_scene_cut(self, frame_u8: np.ndarray) -> bool:
        """Return True when input frame changes abruptly across consecutive frames."""
        if self._prev_input is None or self._prev_input.shape != frame_u8.shape:
            return False
        diff = np.abs(frame_u8.astype(np.float32) - self._prev_input.astype(np.float32))
        return float(np.mean(diff)) >= self.scene_cut_mad

    def _clamp_gain(
        self, frame_u8: np.ndarray, candidate_u8: np.ndarray, reset_gain: bool
    ) -> Tuple[np.ndarray, float]:
        """Clamp luminance gain delta relative to previous frame to avoid pulsing."""
        in_gray = cv2.cvtColor(frame_u8, cv2.COLOR_BGR2GRAY)
        out_gray = cv2.cvtColor(candidate_u8, cv2.COLOR_BGR2GRAY)
        in_mean = max(float(np.mean(in_gray)), 1.0)
        out_mean = max(float(np.mean(out_gray)), 1.0)
        raw_gain = float(np.clip(out_mean / in_mean, 0.25, 4.0))

        if reset_gain or self._prev_gain is None:
            self._prev_gain = raw_gain
            return candidate_u8, raw_gain

        min_gain = max(0.25, self._prev_gain - self.max_gain_delta)
        max_gain = min(4.0, self._prev_gain + self.max_gain_delta)
        clamped_gain = float(np.clip(raw_gain, min_gain, max_gain))
        self._prev_gain = clamped_gain

        if abs(clamped_gain - raw_gain) <= 1e-4:
            return candidate_u8, clamped_gain

        scale = clamped_gain / max(raw_gain, 1e-6)
        adjusted = np.clip(np.round(candidate_u8.astype(np.float32) * scale), 0, 255).astype(np.uint8)
        return adjusted, clamped_gain

    def _blend_temporal(self, candidate_u8: np.ndarray, scene_cut: bool) -> np.ndarray:
        """Blend current output with previous output (alpha ~0.7) unless cut."""
        if (
            scene_cut
            or self._prev_output is None
            or self._prev_output.shape != candidate_u8.shape
        ):
            blended = candidate_u8.copy()
        else:
            mixed = (
                self.blend_alpha * candidate_u8.astype(np.float32)
                + (1.0 - self.blend_alpha) * self._prev_output
            )
            blended = np.clip(np.round(mixed), 0, 255).astype(np.uint8)
        self._prev_output = blended.astype(np.float32)
        return blended

    def process(
        self, frame: np.ndarray
    ) -> Tuple[np.ndarray, float, float, str, Dict[str, object]]:
        """Process one BGR frame and return (output, F, V, severity, flags)."""
        if frame is None or frame.size == 0 or frame.ndim != 3 or frame.shape[2] < 3:
            raise ValueError("Expected a non-empty HxWx3 BGR image frame.")

        frame_u8 = np.clip(frame[:, :, :3], 0, 255).astype(np.uint8)
        scene_cut = self._detect_scene_cut(frame_u8)
        if scene_cut:
            self._prev_output = None
            self._prev_gain = None
            self.dehazer.reset()

        t_det0 = time.perf_counter()
        fog_score, visibility, state, severity, scene_flag = self.detector.update(frame_u8)
        detect_ms = (time.perf_counter() - t_det0) * 1000.0
        low_confidence = scene_flag in ("night", "glare")

        stage_ms: Dict[str, float] = {
            "detect": detect_ms,
            "dehaze": 0.0,
            "enhance": 0.0,
        }

        flags: Dict[str, object] = {
            "state": state,
            "bypassed": False,
            "scene_flag": scene_flag,
            "low_confidence": low_confidence,
            "scene_cut": scene_cut,
            "path": "bypass",
            "gain": 1.0,
            "msr_enabled": self.use_msr,
            "stage_ms": stage_ms,
        }

        # Bypass completely when fog state is OFF
        if state == "OFF":
            flags["bypassed"] = True
            self._prev_input = frame_u8.copy()
            self._prev_output = None
            self._prev_gain = None
            return frame_u8.copy(), fog_score, visibility, severity, flags

        # Low-light / glare path: CLAHE only with low-confidence flag
        if low_confidence:
            flags["path"] = "low_light"
            t_enh0 = time.perf_counter()
            candidate = self.enhancer.apply_clahe(frame_u8, "light")
            stage_ms["enhance"] = (time.perf_counter() - t_enh0) * 1000.0
        elif severity == "light":
            flags["path"] = "light"
            t_enh0 = time.perf_counter()
            candidate = self.enhancer.apply_gamma(frame_u8, mode="day_fog")
            candidate = self.enhancer.apply_clahe(candidate, "light")
            if self.use_msr:
                candidate = self.enhancer.apply_msr(candidate)
            stage_ms["enhance"] = (time.perf_counter() - t_enh0) * 1000.0
        elif severity == "moderate":
            flags["path"] = "moderate"
            t_dh0 = time.perf_counter()
            dehazed = self.dehazer.dehaze(frame_u8, severity="moderate")
            stage_ms["dehaze"] = (time.perf_counter() - t_dh0) * 1000.0
            t_enh0 = time.perf_counter()
            candidate = self.enhancer.apply_clahe(dehazed, "moderate")
            if self.use_msr:
                candidate = self.enhancer.apply_msr(candidate)
            stage_ms["enhance"] = (time.perf_counter() - t_enh0) * 1000.0
        else:
            flags["path"] = "dense"
            t_dh0 = time.perf_counter()
            dehazed = self.dehazer.dehaze(frame_u8, severity="dense")
            stage_ms["dehaze"] = (time.perf_counter() - t_dh0) * 1000.0
            t_enh0 = time.perf_counter()
            candidate = self.enhancer.apply_clahe(dehazed, "dense")
            candidate = self.enhancer.denoise(candidate, "dense")
            candidate = self.enhancer.apply_unsharp_mask(candidate)
            if self.use_msr:
                candidate = self.enhancer.apply_msr(candidate)
            stage_ms["enhance"] = (time.perf_counter() - t_enh0) * 1000.0

        candidate, applied_gain = self._clamp_gain(frame_u8, candidate, reset_gain=scene_cut)
        output = self._blend_temporal(candidate, scene_cut=scene_cut)
        flags["gain"] = round(applied_gain, 4)

        self._prev_input = frame_u8.copy()
        return output, fog_score, visibility, severity, flags


def _write_synthetic_test_video(path: Path, num_frames: int = 45) -> Path:
    """Create a short synthetic video covering clear, dense fog, and a scene cut."""
    width, height = config.FRAME_SIZE
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(path), fourcc, float(config.TARGET_FPS), (width, height))
    if not writer.isOpened():
        raise RuntimeError(f"Could not open video writer for: {path}")

    horizon = int(height * 0.42)
    try:
        for idx in range(num_frames):
            base = np.zeros((height, width, 3), dtype=np.uint8)
            base[:horizon, :] = (190, 175, 160)
            base[horizon:, :] = (75, 78, 82)
            offset = (idx * 6) % 40
            for y in range(horizon + 20, height, 40):
                y0 = min(height - 1, y + offset)
                cv2.line(base, (width // 2, y0), (width // 2, min(height - 1, y0 + 18)), (230, 230, 230), 4)
            cv2.line(base, (int(width * 0.16), height), (int(width * 0.44), horizon), (235, 235, 235), 4)
            cv2.line(base, (int(width * 0.84), height), (int(width * 0.56), horizon), (235, 235, 235), 4)

            if idx < 15:
                # Clear road (should bypass)
                frame = base
            elif idx < 30:
                # Dense fog
                atm = np.full_like(base, 220, dtype=np.float32)
                frame = np.clip(0.22 * base.astype(np.float32) + 0.78 * atm, 0, 255).astype(np.uint8)
            else:
                # Abrupt scene cut to bright glare scene
                atm = np.full_like(base, 235, dtype=np.float32)
                frame = np.clip(0.18 * base.astype(np.float32) + 0.82 * atm, 0, 255).astype(np.uint8)
            writer.write(frame)
    finally:
        writer.release()
    return path


def main() -> None:
    """Run Pipeline on a video file (or generate a synthetic test video)."""
    parser = argparse.ArgumentParser(description="Test Pipeline on a video file.")
    parser.add_argument("video", nargs="?", default=None, help="Optional input video path.")
    parser.add_argument("--out", default="outputs/pipeline_out.mp4", help="Output video path.")
    parser.add_argument("--msr", action="store_true", help="Enable optional 3-scale MSR.")
    parser.add_argument("--max-frames", type=int, default=120, help="Maximum frames to process.")
    args = parser.parse_args()

    if args.video is None:
        in_path = Path("outputs/synthetic_input.mp4")
        in_path.parent.mkdir(parents=True, exist_ok=True)
        _write_synthetic_test_video(in_path)
    else:
        in_path = Path(args.video)

    cap = cv2.VideoCapture(str(in_path))
    if not cap.isOpened():
        raise FileNotFoundError(f"Could not open video: {in_path}")

    fps_in = cap.get(cv2.CAP_PROP_FPS) or float(config.TARGET_FPS)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)) or config.FRAME_SIZE[0]
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) or config.FRAME_SIZE[1]

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(
        str(out_path), cv2.VideoWriter_fourcc(*"mp4v"), fps_in, (width, height)
    )

    pipe = Pipeline(use_msr=args.msr)
    count = 0
    cuts = 0
    t_start = time.perf_counter()
    try:
        while count < args.max_frames:
            ok, frame = cap.read()
            if not ok or frame is None:
                break
            out_frame, f_score, vis, sev, flags = pipe.process(frame)
            writer.write(out_frame)
            if flags["scene_cut"]:
                cuts += 1
            if count % 10 == 0:
                print(
                    f"frame={count:03d} F={f_score:.3f} V={vis:5.1f} "
                    f"sev={sev:<8} path={flags['path']:<9} "
                    f"cut={flags['scene_cut']} low_conf={flags['low_confidence']} "
                    f"gain={flags['gain']:.3f}"
                )
            count += 1
    finally:
        cap.release()
        writer.release()

    elapsed = max(time.perf_counter() - t_start, 1e-6)
    print(f"Processed {count} frames in {elapsed:.2f}s ({count / elapsed:.1f} FPS), cuts={cuts}")
    print(f"Saved output video to {out_path}")


if __name__ == "__main__":
    main()
