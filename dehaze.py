"""Dark Channel Prior (DCP) dehazing module tuned for dense fog.

Implements ``Dehazer``, featuring:
- 15x15 local dark channel computation across BGR channels.
- Atmospheric light ``A`` estimation from the top 0.1% brightest dark-channel
  pixels (excluding saturated headlamp pixels), re-estimated every ``N``
  frames and smoothed over time via EMA.
- Transmission estimation ``t = 1 - omega * dark(I / A)`` with severity-tuned
  ``omega`` (0.85 light, 0.90 moderate, 0.95 dense).
- Fast guided filter refinement at reduced resolution (1/4 by default, or 1/2)
  followed by bilinear upsampling.
- Temporal EMA smoothing of ``t`` across frames (alpha ~0.65) to avoid flicker.
- Soft sky/bright low-saturation region safeguard to prevent halos and color
  shifts.
- Scene radiance recovery ``J = (I - A) / max(t, t0) + A`` clipped to [0, 255].
- A lighter second DCP pass specifically for dense fog.
"""

from typing import Dict, Optional, Tuple

import cv2
import numpy as np

import config


def compute_dark_channel(image: np.ndarray, patch_size: int = config.DCP_PATCH) -> np.ndarray:
    """Compute per-pixel minimum across color channels eroded by patch_size."""
    k = max(1, int(patch_size))
    if k % 2 == 0:
        k += 1
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (k, k))
    min_channel = np.min(image, axis=2)
    return cv2.erode(min_channel, kernel)


def fast_guided_filter(
    guide: np.ndarray,
    src: np.ndarray,
    radius: int = config.GUIDED_RADIUS,
    eps: float = config.GUIDED_EPS,
    scale: float = config.GUIDED_SCALE,
) -> np.ndarray:
    """Edge-preserving fast guided filter evaluated at reduced resolution.

    Parameters
    ----------
    guide : np.ndarray
        Single-channel float32 guidance image normalized to [0, 1].
    src : np.ndarray
        Single-channel float32 filtering input (e.g. raw transmission map).
    radius : int
        Box filter window radius at the reduced resolution.
    eps : float
        Regularization term controlling edge sharpness.
    scale : float
        Downsampling factor in (0, 1] (typically 0.25 or 0.5).
    """
    h, w = guide.shape[:2]
    s = float(np.clip(scale, 0.1, 1.0))
    sw = max(4, int(round(w * s)))
    sh = max(4, int(round(h * s)))

    if sw < w or sh < h:
        guide_sub = cv2.resize(guide, (sw, sh), interpolation=cv2.INTER_AREA)
        src_sub = cv2.resize(src, (sw, sh), interpolation=cv2.INTER_AREA)
    else:
        guide_sub = guide
        src_sub = src

    r = max(1, int(radius))
    ksize = (2 * r + 1, 2 * r + 1)
    border = cv2.BORDER_REFLECT

    mean_i = cv2.boxFilter(guide_sub, cv2.CV_32F, ksize, borderType=border)
    mean_p = cv2.boxFilter(src_sub, cv2.CV_32F, ksize, borderType=border)
    corr_i = cv2.boxFilter(guide_sub * guide_sub, cv2.CV_32F, ksize, borderType=border)
    corr_ip = cv2.boxFilter(guide_sub * src_sub, cv2.CV_32F, ksize, borderType=border)

    var_i = corr_i - mean_i * mean_i
    cov_ip = corr_ip - mean_i * mean_p

    a = cov_ip / (var_i + float(eps))
    b = mean_p - a * mean_i

    mean_a = cv2.boxFilter(a, cv2.CV_32F, ksize, borderType=border)
    mean_b = cv2.boxFilter(b, cv2.CV_32F, ksize, borderType=border)

    if sw < w or sh < h:
        mean_a = cv2.resize(mean_a, (w, h), interpolation=cv2.INTER_LINEAR)
        mean_b = cv2.resize(mean_b, (w, h), interpolation=cv2.INTER_LINEAR)

    refined = mean_a * guide + mean_b
    return np.clip(refined, 0.0, 1.0).astype(np.float32)


class Dehazer:
    """Adaptive Dark Channel Prior dehazer with temporal smoothing."""

    def __init__(
        self,
        patch_size: int = config.DCP_PATCH,
        omega_map: Optional[Dict[str, float]] = None,
        t0_map: Optional[Dict[str, float]] = None,
        a_update_interval: int = config.A_UPDATE_INTERVAL,
        a_smooth_alpha: float = config.A_SMOOTH_ALPHA,
        a_top_percent: float = config.A_TOP_PERCENT,
        a_headlamp_clip: int = config.A_HEADLAMP_CLIP,
        a_min_floor: float = config.A_MIN_FLOOR,
        guided_scale: float = config.GUIDED_SCALE,
        guided_radius: int = config.GUIDED_RADIUS,
        guided_eps: float = config.GUIDED_EPS,
        t_smooth_alpha: float = config.T_SMOOTH_ALPHA,
        second_pass_omega: float = config.DENSE_SECOND_PASS_OMEGA,
        second_pass_t0: float = config.DENSE_SECOND_PASS_T0,
        sky_bright_min: float = config.SKY_BRIGHT_MIN,
        sky_sat_max: float = config.SKY_SAT_MAX,
        sky_t_floor: float = config.SKY_T_FLOOR,
    ) -> None:
        self.patch_size = max(1, int(patch_size))
        self.omega_map = dict(config.OMEGA if omega_map is None else omega_map)
        self.t0_map = dict(config.T0 if t0_map is None else t0_map)
        self.a_update_interval = max(1, int(a_update_interval))
        self.a_smooth_alpha = float(np.clip(a_smooth_alpha, 0.0, 1.0))
        self.a_top_percent = float(np.clip(a_top_percent, 1e-5, 0.2))
        self.a_headlamp_clip = int(a_headlamp_clip)
        self.a_min_floor = float(a_min_floor)
        self.guided_scale = float(guided_scale)
        self.guided_radius = max(1, int(guided_radius))
        self.guided_eps = float(guided_eps)
        self.t_smooth_alpha = float(np.clip(t_smooth_alpha, 0.0, 1.0))
        self.second_pass_omega = float(second_pass_omega)
        self.second_pass_t0 = float(second_pass_t0)
        self.sky_bright_min = float(sky_bright_min)
        self.sky_sat_max = float(sky_sat_max)
        self.sky_t_floor = float(np.clip(sky_t_floor, 0.0, 1.0))
        self.allow_second_pass: bool = True

        self._frame_count: int = 0
        self._a_smooth: Optional[np.ndarray] = None
        self._t_smooth: Optional[np.ndarray] = None
        self._t_shape: Optional[Tuple[int, int]] = None

        self.last_a: Optional[np.ndarray] = None
        self.last_t_mean: float = 1.0
        self.last_sky_ratio: float = 0.0

    def reset(self) -> None:
        """Clear cached atmospheric light, transmission map, and frame counter."""
        self._frame_count = 0
        self._a_smooth = None
        self._t_smooth = None
        self._t_shape = None
        self.last_a = None
        self.last_t_mean = 1.0
        self.last_sky_ratio = 0.0

    def _estimate_atmospheric_light(
        self, frame_u8: np.ndarray, frame_f: np.ndarray
    ) -> np.ndarray:
        """Estimate A from the top 0.1% brightest dark-channel pixels,
        excluding saturated headlamp pixels.
        """
        dark = compute_dark_channel(frame_f, self.patch_size)
        valid_mask = np.max(frame_u8, axis=2) < self.a_headlamp_clip

        if np.any(valid_mask):
            dark_vals = dark[valid_mask]
            pixel_vals = frame_f[valid_mask]
        else:
            dark_vals = dark.reshape(-1)
            pixel_vals = frame_f.reshape(-1, 3)

        num_pixels = dark_vals.size
        top_k = max(1, int(round(num_pixels * self.a_top_percent)))

        if top_k >= num_pixels:
            top_indices = np.arange(num_pixels)
        else:
            top_indices = np.argpartition(dark_vals, -top_k)[-top_k:]

        atm = np.mean(pixel_vals[top_indices], axis=0).astype(np.float32)
        return np.clip(atm, self.a_min_floor, 255.0)

    def _get_atmospheric_light(
        self, frame_u8: np.ndarray, frame_f: np.ndarray
    ) -> np.ndarray:
        """Return EMA-smoothed atmospheric light, re-estimating every N frames."""
        if self._a_smooth is None or (self._frame_count % self.a_update_interval == 0):
            a_new = self._estimate_atmospheric_light(frame_u8, frame_f)
            if self._a_smooth is None:
                self._a_smooth = a_new
            else:
                self._a_smooth = (
                    self.a_smooth_alpha * a_new
                    + (1.0 - self.a_smooth_alpha) * self._a_smooth
                ).astype(np.float32)
        return self._a_smooth

    def _compute_sky_weight(self, frame_u8: np.ndarray) -> np.ndarray:
        """Return a soft [0, 1] mask for very bright, low-saturation sky regions."""
        hsv = cv2.cvtColor(frame_u8, cv2.COLOR_BGR2HSV)
        sat = hsv[:, :, 1].astype(np.float32)
        val = hsv[:, :, 2].astype(np.float32)
        mask = ((val >= self.sky_bright_min) & (sat <= self.sky_sat_max)).astype(np.float32)
        self.last_sky_ratio = float(np.mean(mask))
        # Soft feathering prevents visible transition halos along the horizon
        return cv2.GaussianBlur(mask, (15, 15), 0.0)

    def _estimate_transmission(
        self,
        frame_f: np.ndarray,
        atm_light: np.ndarray,
        omega: float,
        guide_gray: np.ndarray,
    ) -> np.ndarray:
        """Compute raw DCP transmission and refine with the fast guided filter."""
        safe_a = np.maximum(atm_light, self.a_min_floor).reshape(1, 1, 3)
        normalized = frame_f / safe_a
        dark_norm = compute_dark_channel(normalized, self.patch_size)
        t_raw = np.clip(1.0 - float(omega) * dark_norm, 0.0, 1.0).astype(np.float32)
        return fast_guided_filter(
            guide=guide_gray,
            src=t_raw,
            radius=self.guided_radius,
            eps=self.guided_eps,
            scale=self.guided_scale,
        )

    def _apply_sky_safeguard(self, t_map: np.ndarray, sky_weight: np.ndarray) -> np.ndarray:
        """Raise transmission gently inside bright low-saturation sky regions."""
        safe_t = np.maximum(t_map, self.sky_t_floor)
        return ((1.0 - sky_weight) * t_map + sky_weight * safe_t).astype(np.float32)

    @staticmethod
    def _recover_radiance(
        frame_f: np.ndarray,
        t_map: np.ndarray,
        atm_light: np.ndarray,
        t0: float,
    ) -> np.ndarray:
        """Invert the atmospheric scattering model and clip radiance to [0, 255]."""
        t_clamped = np.maximum(t_map, float(t0))[..., np.newaxis]
        a = atm_light.reshape(1, 1, 3)
        recovered = (frame_f - a) / t_clamped + a
        return np.clip(recovered, 0.0, 255.0).astype(np.float32)

    def _smooth_transmission(self, t_curr: np.ndarray) -> np.ndarray:
        """Apply temporal EMA smoothing to transmission to avoid frame flicker."""
        shape = t_curr.shape[:2]
        if self._t_smooth is None or self._t_shape != shape:
            self._t_smooth = t_curr.copy()
            self._t_shape = shape
        else:
            self._t_smooth = (
                self.t_smooth_alpha * t_curr
                + (1.0 - self.t_smooth_alpha) * self._t_smooth
            ).astype(np.float32)
        return self._t_smooth

    def dehaze(self, frame: np.ndarray, severity: str = "moderate") -> np.ndarray:
        """Remove fog from a single BGR uint8 frame for the given severity level.

        Parameters
        ----------
        frame : np.ndarray
            Input HxWx3 BGR uint8 image.
        severity : str
            One of ``"light"``, ``"moderate"``, or ``"dense"``.

        Returns
        -------
        np.ndarray
            Dehazed HxWx3 BGR uint8 image clipped to [0, 255].
        """
        if frame is None or frame.size == 0 or frame.ndim != 3 or frame.shape[2] < 3:
            raise ValueError("Expected a non-empty HxWx3 BGR image frame.")

        frame_u8 = np.clip(frame[:, :, :3], 0, 255).astype(np.uint8)
        frame_f = frame_u8.astype(np.float32)

        tier = str(severity).strip().lower()
        if tier not in self.omega_map:
            tier = "moderate"
        omega = self.omega_map[tier]
        t0 = self.t0_map.get(tier, 0.1)

        atm_light = self._get_atmospheric_light(frame_u8, frame_f)
        self.last_a = atm_light.copy()

        guide_gray = cv2.cvtColor(frame_u8, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0
        sky_weight = self._compute_sky_weight(frame_u8)

        # Primary DCP pass with fast guided filtering, sky safeguard, and EMA
        t_refined = self._estimate_transmission(frame_f, atm_light, omega, guide_gray)
        t_safe = self._apply_sky_safeguard(t_refined, sky_weight)
        t_smooth = self._smooth_transmission(t_safe)
        self.last_t_mean = float(np.mean(t_smooth))

        output_f = self._recover_radiance(frame_f, t_smooth, atm_light, t0)

        # Lighter second pass tuned for dense fog residual haze
        if tier == "dense" and self.allow_second_pass:
            pass1_u8 = output_f.astype(np.uint8)
            pass1_gray = cv2.cvtColor(pass1_u8, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0
            pass1_sky = self._compute_sky_weight(pass1_u8)
            t2 = self._estimate_transmission(
                output_f, atm_light, self.second_pass_omega, pass1_gray
            )
            t2_safe = self._apply_sky_safeguard(t2, pass1_sky)
            output_f = self._recover_radiance(output_f, t2_safe, atm_light, self.second_pass_t0)

        self._frame_count += 1
        return np.clip(np.round(output_f), 0, 255).astype(np.uint8)
