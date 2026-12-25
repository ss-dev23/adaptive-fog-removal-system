"""Fog detection and severity classification module.

Implements FogDetector, which inspects the lower road Region of Interest
(ROI), computes dark channel (D), RMS contrast (C), adaptive Canny edge
density (E), and mean HSV saturation (S), normalizes them against
configurable clear-road and dense-fog reference values, combines them into
a fog score F and visibility score V, applies EMA smoothing and hysteresis
state tracking, classifies severity, and flags non-fog brightness scenes
(night, tunnel, glare) without using brightness as fog evidence.
"""

import argparse
from typing import Dict, Optional, Tuple

import cv2
import numpy as np

import config


def _normalize_feature(value: float, fog_ref: float, clear_ref: float) -> float:
    """Linearly map a feature to [0, 1] with 0 at fog_ref and 1 at clear_ref."""
    denom = clear_ref - fog_ref
    if abs(denom) < 1e-9:
        return 0.0
    return float(np.clip((value - fog_ref) / denom, 0.0, 1.0))


class FogDetector:
    """Stateful real-time fog detector with EMA smoothing and hysteresis.

    Parameters mirror defaults in ``config.py`` and can be overridden per
    instance for calibration or unit testing.
    """

    def __init__(
        self,
        roi_bottom_fraction: float = config.ROI_BOTTOM_FRACTION,
        roi_size: Tuple[int, int] = config.DETECTOR_ROI_SIZE,
        dcp_patch: int = config.DCP_PATCH,
        canny_sigma: float = config.CANNY_SIGMA,
        weights: Optional[Dict[str, float]] = None,
        clear_ref: Optional[Dict[str, float]] = None,
        dense_ref: Optional[Dict[str, float]] = None,
        smooth_alpha: float = config.SMOOTH_ALPHA,
        fog_on: float = config.FOG_ON,
        fog_off: float = config.FOG_OFF,
        severity_light_max: float = config.SEVERITY_LIGHT_MAX,
        severity_dense_min: float = config.SEVERITY_DENSE_MIN,
        brightness_night_max: float = config.BRIGHTNESS_NIGHT_MAX,
        brightness_tunnel_max: float = config.BRIGHTNESS_TUNNEL_MAX,
        brightness_glare_min: float = config.BRIGHTNESS_GLARE_MIN,
        tunnel_highlight_pixel: int = config.TUNNEL_HIGHLIGHT_PIXEL,
        tunnel_highlight_ratio: float = config.TUNNEL_HIGHLIGHT_RATIO,
    ) -> None:
        self.roi_bottom_fraction = roi_bottom_fraction
        self.roi_size = roi_size
        self.dcp_patch = max(1, int(dcp_patch))
        self.canny_sigma = canny_sigma
        self.weights = dict(config.WEIGHTS if weights is None else weights)
        self.clear_ref = dict(config.FOG_REF_CLEAR if clear_ref is None else clear_ref)
        self.dense_ref = dict(config.FOG_REF_DENSE if dense_ref is None else dense_ref)
        self.smooth_alpha = smooth_alpha
        self.fog_on = fog_on
        self.fog_off = fog_off
        self.severity_light_max = severity_light_max
        self.severity_dense_min = severity_dense_min
        self.brightness_night_max = brightness_night_max
        self.brightness_tunnel_max = brightness_tunnel_max
        self.brightness_glare_min = brightness_glare_min
        self.tunnel_highlight_pixel = tunnel_highlight_pixel
        self.tunnel_highlight_ratio = tunnel_highlight_ratio

        self._dark_kernel = cv2.getStructuringElement(
            cv2.MORPH_RECT, (self.dcp_patch, self.dcp_patch)
        )
        self._f_smooth: Optional[float] = None
        self._is_fog_on: bool = False
        self.last_features: Dict[str, float] = {}

    def reset(self) -> None:
        """Reset EMA smoothing history and hysteresis state."""
        self._f_smooth = None
        self._is_fog_on = False
        self.last_features = {}

    def _extract_roi(self, frame: np.ndarray) -> np.ndarray:
        """Crop the lower road ROI and down-scale it to ``self.roi_size``."""
        if frame is None or frame.size == 0 or frame.ndim != 3:
            raise ValueError("Expected a non-empty HxWxC BGR image frame.")
        height = frame.shape[0]
        start_y = int(round(height * (1.0 - self.roi_bottom_fraction)))
        start_y = min(max(0, start_y), height - 1)
        roi = frame[start_y:, :, :3]
        return cv2.resize(roi, self.roi_size, interpolation=cv2.INTER_AREA)

    def _compute_raw_features(self, roi_bgr: np.ndarray) -> Tuple[float, float, float, float, np.ndarray]:
        """Compute raw (C, E, S, D) metrics in [0, 1] and grayscale ROI."""
        gray = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2GRAY)

        # C: RMS contrast of normalized luminance
        gray_norm = gray.astype(np.float32) / 255.0
        rms_contrast = float(np.std(gray_norm))

        # E: Canny edge density with median-based adaptive thresholds
        median_val = float(np.median(gray))
        if median_val <= 0.0:
            edges = np.zeros_like(gray)
        else:
            lower = int(max(0, (1.0 - self.canny_sigma) * median_val))
            upper = int(min(255, (1.0 + self.canny_sigma) * median_val))
            if upper <= lower:
                upper = min(255, lower + 1)
            edges = cv2.Canny(gray, lower, upper)
        edge_density = float(np.count_nonzero(edges) / edges.size)

        # S: Mean HSV saturation normalized to [0, 1]
        hsv = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2HSV)
        mean_saturation = float(np.mean(hsv[:, :, 1]) / 255.0)

        # D: Mean dark channel over a dcp_patch x dcp_patch window normalized to [0, 1]
        min_channel = np.min(roi_bgr, axis=2)
        dark_channel = cv2.erode(min_channel, self._dark_kernel)
        mean_dark = float(np.mean(dark_channel) / 255.0)

        return rms_contrast, edge_density, mean_saturation, mean_dark, gray

    def _classify_scene(self, gray: np.ndarray) -> str:
        """Flag night, tunnel, or glare scenes from brightness alone."""
        mean_brightness = float(np.mean(gray))
        highlight_ratio = float(np.mean(gray >= self.tunnel_highlight_pixel))

        if mean_brightness >= self.brightness_glare_min:
            return "glare"
        if (
            mean_brightness <= self.brightness_tunnel_max
            and highlight_ratio >= self.tunnel_highlight_ratio
        ):
            return "tunnel"
        if mean_brightness <= self.brightness_night_max:
            return "night"
        return "normal"

    def _classify_severity(self, fog_score: float) -> str:
        """Map smoothed fog score F to light, moderate, or dense severity."""
        if fog_score < self.severity_light_max:
            return "light"
        if fog_score < self.severity_dense_min:
            return "moderate"
        return "dense"

    def update(self, frame: np.ndarray) -> Tuple[float, float, str, str, str]:
        """Process one BGR frame and return (F, V, state, severity, scene_flag)."""
        roi_bgr = self._extract_roi(frame)
        c_raw, e_raw, s_raw, d_raw, gray = self._compute_raw_features(roi_bgr)

        # Normalize to [0, 1]: D = 0 clear -> 1 dense; C, E, S = 1 clear -> 0 dense
        d_norm = _normalize_feature(d_raw, self.clear_ref["D"], self.dense_ref["D"])
        c_norm = _normalize_feature(c_raw, self.dense_ref["C"], self.clear_ref["C"])
        e_norm = _normalize_feature(e_raw, self.dense_ref["E"], self.clear_ref["E"])
        s_norm = _normalize_feature(s_raw, self.dense_ref["S"], self.clear_ref["S"])

        # Raw fog score F (brightness is intentionally excluded)
        f_raw = (
            self.weights["D"] * d_norm
            + self.weights["C"] * (1.0 - c_norm)
            + self.weights["E"] * (1.0 - e_norm)
            + self.weights["S"] * (1.0 - s_norm)
        )
        f_raw = float(np.clip(f_raw, 0.0, 1.0))

        # Exponential moving average smoothing
        if self._f_smooth is None:
            self._f_smooth = f_raw
        else:
            self._f_smooth = (
                self.smooth_alpha * f_raw
                + (1.0 - self.smooth_alpha) * self._f_smooth
            )

        fog_score = float(self._f_smooth)
        visibility = float(100.0 * (1.0 - fog_score))

        # Hysteresis state transition
        if not self._is_fog_on and fog_score > self.fog_on:
            self._is_fog_on = True
        elif self._is_fog_on and fog_score < self.fog_off:
            self._is_fog_on = False
        state = "ON" if self._is_fog_on else "OFF"

        severity = self._classify_severity(fog_score)
        scene_flag = self._classify_scene(gray)

        self.last_features = {
            "C_raw": c_raw,
            "E_raw": e_raw,
            "S_raw": s_raw,
            "D_raw": d_raw,
            "C_norm": c_norm,
            "E_norm": e_norm,
            "S_norm": s_norm,
            "D_norm": d_norm,
            "F_raw": f_raw,
            "mean_brightness": float(np.mean(gray)),
        }

        return fog_score, visibility, state, severity, scene_flag


def _build_sample_image(size: Tuple[int, int] = config.FRAME_SIZE) -> np.ndarray:
    """Create a simple synthetic hazy road BGR image for quick smoke testing."""
    width, height = size
    frame = np.full((height, width, 3), 185, dtype=np.uint8)
    # Subtle lane markings in the lower road region
    cv2.line(frame, (int(width * 0.2), height), (int(width * 0.45), int(height * 0.45)), (215, 215, 215), 4)
    cv2.line(frame, (int(width * 0.8), height), (int(width * 0.55), int(height * 0.45)), (215, 215, 215), 4)
    # Darker asphalt texture blended with light haze
    frame[int(height * 0.45) :, :] = (
        0.35 * np.array([120, 125, 130], dtype=np.float32)
        + 0.65 * frame[int(height * 0.45) :, :].astype(np.float32)
    ).astype(np.uint8)
    return frame


def main() -> None:
    """Run FogDetector on a single image path or a synthetic sample frame."""
    parser = argparse.ArgumentParser(description="Test FogDetector on a single image.")
    parser.add_argument("image", nargs="?", default=None, help="Optional path to a BGR image file.")
    args = parser.parse_args()

    if args.image is not None:
        frame = cv2.imread(args.image)
        if frame is None:
            raise FileNotFoundError(f"Could not read image: {args.image}")
    else:
        frame = _build_sample_image()

    detector = FogDetector()
    fog_score, visibility, state, severity, scene_flag = detector.update(frame)

    print(f"F (fog score) : {fog_score:.4f}")
    print(f"V (visibility): {visibility:.2f}")
    print(f"state         : {state}")
    print(f"severity      : {severity}")
    print(f"scene_flag    : {scene_flag}")
    print("features      :", {k: round(v, 4) for k, v in detector.last_features.items()})


if __name__ == "__main__":
    main()
