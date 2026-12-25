"""Configuration constants and thresholds for the Real-Time Adaptive Fog
Removal and Visibility Enhancement System for Vehicle Camera.

Centralizes frame geometry, fog detection hysteresis thresholds, severity
band boundaries, visibility warning triggers, feature weights, CLAHE
parameters, and Dark Channel Prior (DCP) dehazing settings.
"""

from typing import Dict, Tuple

# Video capture and Region of Interest (ROI) geometry
FRAME_SIZE: Tuple[int, int] = (640, 480)
TARGET_FPS: int = 30
ROI_BOTTOM_FRACTION: float = 0.6

# Fog detection hysteresis thresholds and temporal smoothing
FOG_ON: float = 0.40
FOG_OFF: float = 0.30
SMOOTH_ALPHA: float = 0.2

# Fog severity classification boundaries
SEVERITY_LIGHT_MAX: float = 0.55
SEVERITY_DENSE_MIN: float = 0.70

# Low-visibility warning thresholds (visibility score in [0, 100]) and hold time
WARN_V_ON: int = 45
WARN_V_OFF: int = 55
WARN_HOLD_SEC: int = 2

# Weighted fog-score indicator contributions:
# D = dark channel density, C = contrast loss, E = edge density loss, S = saturation loss
WEIGHTS: Dict[str, float] = {
    "D": 0.35,
    "C": 0.25,
    "E": 0.25,
    "S": 0.15,
}

# Adaptive CLAHE enhancement parameters per severity tier
CLAHE_CLIP: Dict[str, float] = {
    "light": 2.0,
    "moderate": 3.0,
    "dense": 4.0,
}
CLAHE_TILES: Tuple[int, int] = (8, 8)

# Dark Channel Prior (DCP) dehazing parameters per severity tier
DCP_PATCH: int = 15
OMEGA: Dict[str, float] = {
    "light": 0.85,
    "moderate": 0.9,
    "dense": 0.95,
}
T0: Dict[str, float] = {
    "light": 0.1,
    "moderate": 0.1,
    "dense": 0.15,
}

# FogDetector down-scaled ROI dimensions (width, height) and Canny threshold spread
DETECTOR_ROI_SIZE: Tuple[int, int] = (160, 120)
CANNY_SIGMA: float = 0.33

# Clear-road and dense-fog reference values for 0-1 feature normalization
# Raw features are measured in [0, 1]:
#   D = mean dark channel / 255, C = RMS contrast / 255,
#   E = Canny edge density, S = mean HSV saturation / 255
FOG_REF_CLEAR: Dict[str, float] = {
    "D": 0.10,
    "C": 0.25,
    "E": 0.12,
    "S": 0.35,
}
FOG_REF_DENSE: Dict[str, float] = {
    "D": 0.65,
    "C": 0.06,
    "E": 0.02,
    "S": 0.08,
}

# Mean-brightness thresholds (0-255) used only for scene flagging (never fog evidence)
BRIGHTNESS_NIGHT_MAX: float = 45.0
BRIGHTNESS_TUNNEL_MAX: float = 75.0
BRIGHTNESS_GLARE_MIN: float = 205.0
TUNNEL_HIGHLIGHT_PIXEL: int = 220
TUNNEL_HIGHLIGHT_RATIO: float = 0.03

# Atmospheric light (A) estimation and temporal smoothing
A_UPDATE_INTERVAL: int = 10
A_SMOOTH_ALPHA: float = 0.15
A_TOP_PERCENT: float = 0.001
A_HEADLAMP_CLIP: int = 250
A_MIN_FLOOR: float = 1e-3

# Fast guided filter parameters (run at reduced scale, then upsample)
GUIDED_SCALE: float = 0.25
GUIDED_RADIUS: int = 12
GUIDED_EPS: float = 1e-3

# Transmission temporal smoothing alpha across frames
T_SMOOTH_ALPHA: float = 0.65

# Lighter second DCP pass parameters for dense fog
DENSE_SECOND_PASS_OMEGA: float = 0.45
DENSE_SECOND_PASS_T0: float = 0.25

# Sky / bright low-saturation region safeguard to prevent halos and color shift
SKY_BRIGHT_MIN: float = 200.0
SKY_SAT_MAX: float = 45.0
SKY_T_FLOOR: float = 0.55

# Enhancer: precomputed gamma LUTs (>1 daytime fog, <1 dark scenes)
GAMMA_DAY_FOG: float = 1.15
GAMMA_DARK: float = 0.75

# Enhancer: adaptive mild unsharp mask and noise estimation thresholds
UNSHARP_AMOUNT: float = 0.35
UNSHARP_SIGMA: float = 1.2
NOISE_LOW: float = 2.0
NOISE_HIGH: float = 12.0

# Enhancer: dense-fog post-dehaze bilateral denoising parameters
DENOISE_BILATERAL_D: int = 5
DENOISE_BILATERAL_SIGMA_COLOR: float = 35.0
DENOISE_BILATERAL_SIGMA_SPACE: float = 35.0

# Enhancer: optional Multi-Scale Retinex (3 Gaussian scales)
MSR_SIGMAS: Tuple[float, float, float] = (15.0, 80.0, 250.0)

# Pipeline: temporal output blend, scene-cut reset, and frame gain clamping
PIPELINE_BLEND_ALPHA: float = 0.7
SCENE_CUT_MAD: float = 42.0
MAX_GAIN_DELTA: float = 0.08

# Live real-time runner defaults
LIVE_A_UPDATE_INTERVAL: int = 20
LIVE_CAMERA_RETRY_SEC: float = 2.0
LIVE_FRAME_TIMEOUT_SEC: float = 1.5
LIVE_FPS_LOW: float = 15.0
LIVE_FPS_HIGH: float = 25.0
LIVE_QUALITY_COOLDOWN_SEC: float = 1.0
LIVE_SCALE_STEPS: Tuple[float, ...] = (0.5, 0.75, 1.0)
LIVE_STRENGTH_STEP: float = 0.05
LIVE_VIS_GREEN_MIN: float = 60.0




