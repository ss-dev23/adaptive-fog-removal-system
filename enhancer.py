"""Adaptive visibility enhancement module.

Implements ``Enhancer``, providing:
- Precomputed gamma lookup tables (LUTs): gamma > 1 for daytime fog,
  gamma < 1 for dark scenes.
- Cached CLAHE objects on the LAB L channel (created once per severity tier):
  clip 2.0 (light), 3.0 (moderate), 4.0 (dense) with 8x8 tiles.
- Noise-adaptive mild unsharp mask that reduces sharpening when sensor noise
  is high.
- Post-dehaze denoising restricted to dense fog (bilateral by default, or
  fastNlMeansDenoisingColored when requested).
- Optional Multi-Scale Retinex (3 Gaussian scales) gated behind a boolean flag.
"""

from typing import Dict, Optional, Tuple

import cv2
import numpy as np

import config


def build_gamma_lut(gamma: float) -> np.ndarray:
    """Build a 256-entry uint8 lookup table for ``(x / 255) ** gamma``."""
    g = max(0.05, float(gamma))
    indices = np.arange(256, dtype=np.float32) / 255.0
    table = np.power(indices, g) * 255.0
    return np.clip(np.round(table), 0, 255).astype(np.uint8)


class Enhancer:
    """Reusable image enhancer with precomputed LUTs and cached CLAHE."""

    def __init__(
        self,
        clahe_clip: Optional[Dict[str, float]] = None,
        clahe_tiles: Tuple[int, int] = config.CLAHE_TILES,
        gamma_day_fog: float = config.GAMMA_DAY_FOG,
        gamma_dark: float = config.GAMMA_DARK,
        unsharp_amount: float = config.UNSHARP_AMOUNT,
        unsharp_sigma: float = config.UNSHARP_SIGMA,
        noise_low: float = config.NOISE_LOW,
        noise_high: float = config.NOISE_HIGH,
        bilateral_d: int = config.DENOISE_BILATERAL_D,
        bilateral_sigma_color: float = config.DENOISE_BILATERAL_SIGMA_COLOR,
        bilateral_sigma_space: float = config.DENOISE_BILATERAL_SIGMA_SPACE,
        denoise_method: str = "bilateral",
        msr_sigmas: Tuple[float, float, float] = config.MSR_SIGMAS,
        use_msr: bool = False,
    ) -> None:
        self.clahe_clip = dict(config.CLAHE_CLIP if clahe_clip is None else clahe_clip)
        self.clahe_tiles = tuple(int(v) for v in clahe_tiles)
        self.gamma_day_fog = float(gamma_day_fog)
        self.gamma_dark = float(gamma_dark)
        self.unsharp_amount = float(unsharp_amount)
        self.unsharp_sigma = float(unsharp_sigma)
        self.noise_low = float(noise_low)
        self.noise_high = float(noise_high)
        self.bilateral_d = int(bilateral_d)
        self.bilateral_sigma_color = float(bilateral_sigma_color)
        self.bilateral_sigma_space = float(bilateral_sigma_space)
        self.denoise_method = str(denoise_method).strip().lower()
        self.msr_sigmas = tuple(float(s) for s in msr_sigmas)
        self.use_msr = bool(use_msr)

        # Precompute gamma LUTs once
        self._gamma_luts: Dict[str, np.ndarray] = {
            "day_fog": build_gamma_lut(self.gamma_day_fog),
            "dark": build_gamma_lut(self.gamma_dark),
        }
        self._custom_gamma_luts: Dict[float, np.ndarray] = {}

        # Create CLAHE objects once per severity tier
        self._clahe_by_tier: Dict[str, cv2.CLAHE] = {
            tier: cv2.createCLAHE(
                clipLimit=float(clip),
                tileGridSize=self.clahe_tiles,
            )
            for tier, clip in self.clahe_clip.items()
        }

        self.last_noise_sigma: float = 0.0
        self.last_sharpen_amount: float = 0.0

    def _get_gamma_lut(self, mode: str = "day_fog", gamma: Optional[float] = None) -> np.ndarray:
        if gamma is not None:
            key = round(float(gamma), 3)
            if key not in self._custom_gamma_luts:
                self._custom_gamma_luts[key] = build_gamma_lut(key)
            return self._custom_gamma_luts[key]
        if mode not in self._gamma_luts:
            mode = "day_fog"
        return self._gamma_luts[mode]

    def apply_gamma(
        self,
        frame: np.ndarray,
        mode: str = "day_fog",
        gamma: Optional[float] = None,
    ) -> np.ndarray:
        """Apply a precomputed gamma LUT (>1 daytime fog, <1 dark scenes)."""
        lut = self._get_gamma_lut(mode=mode, gamma=gamma)
        return cv2.LUT(frame, lut)

    def apply_clahe(self, frame: np.ndarray, severity: str = "moderate") -> np.ndarray:
        """Apply cached CLAHE on the LAB L channel for the given severity tier."""
        tier = str(severity).strip().lower()
        if tier not in self._clahe_by_tier:
            tier = "moderate"
        clahe = self._clahe_by_tier[tier]

        lab = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB)
        l_ch, a_ch, b_ch = cv2.split(lab)
        l_eq = clahe.apply(l_ch)
        merged = cv2.merge((l_eq, a_ch, b_ch))
        return cv2.cvtColor(merged, cv2.COLOR_LAB2BGR)

    def estimate_noise(self, frame: np.ndarray) -> float:
        """Estimate luminance noise sigma robustly using Laplacian MAD."""
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY).astype(np.float32)
        lap = cv2.Laplacian(gray, cv2.CV_32F)
        mad = float(np.median(np.abs(lap)))
        sigma = mad * 1.4826 / float(np.sqrt(20.0))
        self.last_noise_sigma = sigma
        return sigma

    def apply_unsharp_mask(self, frame: np.ndarray) -> np.ndarray:
        """Apply a mild unsharp mask, attenuated automatically in noisy frames."""
        noise_sigma = self.estimate_noise(frame)
        denom = max(self.noise_high - self.noise_low, 1e-6)
        reduction = float(np.clip((noise_sigma - self.noise_low) / denom, 0.0, 0.85))
        eff_amount = self.unsharp_amount * (1.0 - reduction)
        self.last_sharpen_amount = eff_amount

        if eff_amount <= 1e-4:
            return frame.copy()

        frame_f = frame.astype(np.float32)
        blurred = cv2.GaussianBlur(frame_f, (0, 0), self.unsharp_sigma)
        sharpened = frame_f + eff_amount * (frame_f - blurred)
        return np.clip(np.round(sharpened), 0, 255).astype(np.uint8)

    def denoise(self, frame: np.ndarray, severity: str = "dense") -> np.ndarray:
        """Apply post-dehaze denoising strictly for dense fog."""
        tier = str(severity).strip().lower()
        if tier != "dense":
            return frame
        if self.denoise_method == "nlm":
            return cv2.fastNlMeansDenoisingColored(frame, None, 6, 6, 7, 15)
        return cv2.bilateralFilter(
            frame,
            d=self.bilateral_d,
            sigmaColor=self.bilateral_sigma_color,
            sigmaSpace=self.bilateral_sigma_space,
        )

    def apply_msr(self, frame: np.ndarray) -> np.ndarray:
        """Apply optional 3-scale Multi-Scale Retinex (MSR) enhancement."""
        img_f = frame.astype(np.float32) + 1.0
        log_img = np.log(img_f)
        retinex = np.zeros_like(img_f, dtype=np.float32)

        for sigma in self.msr_sigmas:
            blur = cv2.GaussianBlur(img_f, (0, 0), sigma) + 1.0
            retinex += log_img - np.log(blur)
        retinex /= max(1, len(self.msr_sigmas))

        out = np.empty_like(retinex, dtype=np.float32)
        for ch in range(3):
            channel = retinex[:, :, ch]
            lo = float(np.percentile(channel, 1.0))
            hi = float(np.percentile(channel, 99.0))
            if hi - lo < 1e-6:
                out[:, :, ch] = frame[:, :, ch].astype(np.float32)
            else:
                out[:, :, ch] = np.clip((channel - lo) * (255.0 / (hi - lo)), 0.0, 255.0)

        return np.clip(np.round(out), 0, 255).astype(np.uint8)

    def enhance(
        self,
        frame: np.ndarray,
        severity: str = "moderate",
        scene_flag: str = "normal",
        use_msr: Optional[bool] = None,
    ) -> np.ndarray:
        """Run the severity-appropriate post-dehaze enhancement chain."""
        out = frame
        msr_active = self.use_msr if use_msr is None else bool(use_msr)
        tier = str(severity).strip().lower()

        if scene_flag in ("night", "glare"):
            # Low-light / glare fallback: CLAHE only
            return self.apply_clahe(out, "light")

        if tier == "light":
            out = self.apply_gamma(out, mode="day_fog")
            out = self.apply_clahe(out, "light")
        elif tier == "moderate":
            out = self.apply_clahe(out, "moderate")
        else:
            out = self.apply_clahe(out, "dense")
            out = self.denoise(out, "dense")
            out = self.apply_unsharp_mask(out)

        if msr_active:
            out = self.apply_msr(out)
        return out
