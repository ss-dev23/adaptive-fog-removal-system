# Real-Time Adaptive Fog Removal and Visibility Enhancement System for Vehicle Camera

> **Disclaimer:** Assistive prototype only. It does not control the vehicle, cannot recover objects completely hidden by fog, and the driver remains responsible.

## Overview

A modular Python 3 computer vision prototype designed to detect road fog in real time, classify severity, adaptively dehaze and enhance forward-facing vehicle camera frames, and raise low-visibility driver warnings without destabilizing frame brightness or flickering across time.

## Key Features

- **Multi-Cue Fog Detection (`fog_detector.py`)**: Evaluates the lower 60% road ROI at `160×120` using dark channel density (`D`), RMS contrast (`C`), adaptive Canny edge density (`E`), and mean HSV saturation (`S`), smoothed with EMA (`alpha=0.2`) and hysteresis (`ON > 0.40`, `OFF < 0.30`). Brightness is used solely for `night`, `tunnel`, and `glare` scene flags—never as fog evidence.
- **Dense-Fog Tuned DCP Dehazing (`dehaze.py`)**: `15×15` dark channel, top `0.1%` atmospheric light `A` estimation excluding saturated headlamps (re-estimated every `N` frames with EMA), fast guided filter refinement at `1/4` scale, transmission EMA (`alpha=0.65`), soft sky/bright low-saturation safeguard, and a lighter second pass for dense fog.
- **Adaptive Enhancement (`enhancer.py`)**: Precomputed gamma LUTs (`>1` daytime fog, `<1` dark scenes), cached LAB `L`-channel CLAHE objects (`2.0`, `3.0`, `4.0` with `8×8` tiles), noise-adaptive mild unsharp mask, dense-only bilateral/NLM denoising, and optional 3-scale Multi-Scale Retinex (`use_msr=True`).
- **Hysteresis Pipeline (`pipeline.py`)**: Bypasses when fog state is `OFF`; routes `light`, `moderate`, `dense`, and `night`/`glare` (`low_confidence=True`) chains; clamps frame-to-frame luminance gain delta (`±0.08`); blends temporally (`alpha=0.7`); and resets state on scene cuts.
- **Three-Thread Real-Time Loop (`live.py`)**: Drop-oldest one-frame queues across capture, process, and display threads; `CAP_PROP_BUFFERSIZE = 1`; `CAMERA FAULT` display with 2-second retry; OpenCL/CUDA detection with CPU fallback; adaptive quality scaling (`< 15 FPS` down, `> 25 FPS` up); demo (`BEFORE | AFTER`) and driving (green/orange/red visibility indicator) modes; keyboard shortcuts (`q`, `m`, `s`, `r`, `t`, `c`, `+`/`-`).
- **Visibility Alerts & Optional GPIO (`alert.py`)**: Raises a red banner after `V < 45` continuously for 2 seconds (dense fog displays `"DENSE FOG - REDUCE SPEED, USE FOG LAMPS"`), clears at `V > 55`, and includes a disabled-by-default laptop-safe GPIO hook.
- **Telemetry & Live Tuning (`live.py`)**: Logs CSV (`timestamp, F, V, severity, FPS, capture_ms, detect_ms, dehaze_ms, enhance_ms, display_ms`) and provides OpenCV trackbars with a clickable `SAVE config.json` button.
- **Synthetic Fog, Benchmarking & Validation**: `make_fog.py` (Koschmieder model, 4 beta levels), `benchmark.py` (4-method comparison, CSV, bar charts, grids, PASS/FAIL table), and `test_scenarios.py` (clear, tunnel, glare, night + 30-minute `--endurance` logger).

## Architecture & Processing Flow

```text
Camera / Video (CAP_PROP_BUFFERSIZE=1)
        │
        ▼  [Capture Thread] ── resize (640x480) ── LatestFrameSlot (size=1)
        │                                                │
        ▼                                                ▼
  [Process Thread] ◄───────────────────────────── drops stale frames
   1. FogDetector.update(frame)  ──► F, V, state, severity, scene_flag
   2. Pipeline.process(frame)
        ├─ state == "OFF"        ──► Bypass (original frame)
        ├─ night / glare         ──► CLAHE only (low_confidence=True)
        ├─ light                 ──► Gamma (>1) + CLAHE (2.0)
        ├─ moderate              ──► DCP + Guided Filter + CLAHE (3.0)
        └─ dense                 ──► 2-Pass DCP + CLAHE (4.0) + Denoise + Unsharp
      + Gain clamp (±0.08) + Temporal blend (alpha=0.7) + Scene-cut reset
   3. AlertManager.update(V, severity) ──► Hold 2s (<45 ON / >55 OFF) + GPIO hook
        │
        ▼  LatestFrameSlot (size=1)
  [Display Thread]
   - Demo mode (BEFORE | AFTER) or Driving mode (large VIS indicator)
   - Red alert banner, HUD metrics, optional MP4 recording, CSV telemetry
   - OpenCV trackbar TuningPanel (saves tuned parameters to config.json)
```

### FPS Bottleneck

The primary FPS bottleneck is the **DCP dehazing stage (`dehaze.py`)**, especially on CPU in **`dense` mode** because it executes:
1. Full-resolution `15×15` dark-channel morphological erosion per pass (`cv2.erode`).
2. `cv2.boxFilter` passes inside the guided filter (mitigated by running at `GUIDED_SCALE=0.25`).
3. A second DCP pass for dense fog (doubling dark-channel + guided-filter + radiance-recovery work).

Secondary cost comes from dense-only `cv2.bilateralFilter` and LAB/HSV color conversions in `enhancer.py`. In `live.py`, the `AdaptiveQualityController` mitigates this automatically by disabling the second pass first and then stepping down processing scale (`1.0 → 0.75 → 0.5`) when FPS drops below `15`.

## Project Structure

- `config.py` — Centralized thresholds, reference values, and algorithm parameters (62 constants).
- `fog_detector.py` — `FogDetector` class and single-image CLI smoke test.
- `dehaze.py` — `Dehazer` class, `compute_dark_channel`, and `fast_guided_filter`.
- `enhancer.py` — `Enhancer` class (LUT gamma, cached LAB CLAHE, unsharp mask, denoise, optional MSR).
- `pipeline.py` — `Pipeline` class orchestrating detection, chains, blending, gain clamping, and video CLI test.
- `alert.py` — `AlertManager` and safe disabled-by-default `GPIOAlertHook`.
- `live.py` — `LiveRunner`, `TelemetryLogger`, `TuningPanel`, and `AdaptiveQualityController`.
- `make_fog.py` — Synthetic Koschmieder fog generator CLI for image folders and videos.
- `benchmark.py` — Multi-level benchmark suite with CSV, bar charts, grids, and PASS/FAIL table.
- `test_scenarios.py` — Clear, tunnel, glare, and night tests plus 30-minute `--endurance` logger.
- `test_dehaze.py` — Saves `before.png`, `after.png`, and `comparison.png`.
- `test_live.py` — 60-second live runner FPS, p95 latency, and dropped-frame test.
- `requirements.txt` — Python package dependencies.

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Usage Commands

### Live Real-Time Loop (`live.py`)

```bash
# Live webcam in demo (BEFORE | AFTER) mode with recording
python3 live.py --source 0 --mode demo --save outputs/live.mp4

# Driving mode with CSV logging and OpenCV trackbar tuning panel
python3 live.py --source 0 --mode driving --tune --log outputs/telemetry.csv

# Run on a video file with optional GPIO hook (safe no-op on laptops)
python3 live.py --source path/to/road.mp4 --mode driving --gpio
```

Keys: `q` quit · `m` toggle demo/driving · `s` save snapshot · `r` toggle recording · `t` toggle tuning panel · `c` save `config.json` · `+`/`-` adjust dehaze strength.

### Synthetic Fog Generator (`make_fog.py`)

```bash
# Process a folder of clear images across all 4 beta levels
python3 make_fog.py --input path/to/images --level all --out outputs/synthetic_fog

# Process a single video at dense fog (beta=0.02)
python3 make_fog.py --input path/to/road.mp4 --level dense --out outputs/synthetic_fog
```

### Benchmark Suite (`benchmark.py`)

```bash
python3 benchmark.py --out outputs/benchmark --repeats 5
# Optional custom reference image:
python3 benchmark.py --image path/to/clear_road.jpg --out outputs/benchmark
```

### Validation & Tests

```bash
python3 fog_detector.py [path/to/road.jpg]
python3 test_dehaze.py [path/to/foggy.jpg] --severity dense --out-dir outputs
python3 pipeline.py [path/to/video.mp4] --out outputs/pipeline_out.mp4
python3 test_live.py --duration 60 --mode driving
python3 test_scenarios.py
python3 test_scenarios.py --endurance --duration 1800 --log outputs/endurance_log.csv
```

## Key Parameters (`config.py`)

| Parameter | Default | Description |
| --- | --- | --- |
| `FRAME_SIZE` | `(640, 480)` | Target frame dimensions `(width, height)` |
| `TARGET_FPS` | `30` | Real-time processing target frame rate |
| `ROI_BOTTOM_FRACTION` | `0.6` | Lower frame fraction used as road ROI |
| `DETECTOR_ROI_SIZE` | `(160, 120)` | Down-scaled ROI dimensions for `FogDetector` |
| `FOG_ON` / `FOG_OFF` | `0.40` / `0.30` | Fog detection hysteresis thresholds |
| `SMOOTH_ALPHA` | `0.2` | EMA smoothing alpha for fog score `F` |
| `SEVERITY_LIGHT_MAX` | `0.55` | Upper bound for `light` fog severity |
| `SEVERITY_DENSE_MIN` | `0.70` | Lower bound for `dense` fog severity |
| `WARN_V_ON` / `WARN_V_OFF` | `45` / `55` | Low-visibility warning hysteresis thresholds |
| `WARN_HOLD_SEC` | `2` | Continuous low-visibility duration before alert |
| `WEIGHTS` | `{"D":0.35,"C":0.25,"E":0.25,"S":0.15}` | Weighted fog score indicator contributions |
| `FOG_REF_CLEAR` | `{"D":0.10,"C":0.25,"E":0.12,"S":0.35}` | Clear-road raw feature references (0–1) |
| `FOG_REF_DENSE` | `{"D":0.65,"C":0.06,"E":0.02,"S":0.08}` | Dense-fog raw feature references (0–1) |
| `DCP_PATCH` | `15` | Dark Channel Prior patch window size |
| `OMEGA` | `{"light":0.85,"moderate":0.9,"dense":0.95}` | Haze removal strength per severity |
| `T0` | `{"light":0.1,"moderate":0.1,"dense":0.15}` | Minimum transmission lower bound per severity |
| `A_UPDATE_INTERVAL` / `LIVE_A_UPDATE_INTERVAL` | `10` / `20` | Frame interval for atmospheric light re-estimation |
| `A_SMOOTH_ALPHA` | `0.15` | EMA smoothing alpha for atmospheric light `A` |
| `A_TOP_PERCENT` / `A_HEADLAMP_CLIP` | `0.001` / `250` | Top 0.1% selection excluding saturated headlamps |
| `GUIDED_SCALE` / `GUIDED_RADIUS` / `GUIDED_EPS` | `0.25` / `12` / `1e-3` | Fast guided filter settings |
| `T_SMOOTH_ALPHA` | `0.65` | Transmission map temporal EMA smoothing |
| `DENSE_SECOND_PASS_OMEGA` / `T0` | `0.45` / `0.25` | Lighter second DCP pass for dense fog |
| `SKY_BRIGHT_MIN` / `SKY_SAT_MAX` / `SKY_T_FLOOR` | `200.0` / `45.0` / `0.55` | Sky/bright low-saturation safeguard |
| `CLAHE_CLIP` / `CLAHE_TILES` | `{"light":2.0,"moderate":3.0,"dense":4.0}` / `(8,8)` | Cached LAB `L`-channel CLAHE settings |
| `GAMMA_DAY_FOG` / `GAMMA_DARK` | `1.15` / `0.75` | Precomputed gamma LUT exponents |
| `UNSHARP_AMOUNT` / `UNSHARP_SIGMA` | `0.35` / `1.2` | Noise-adaptive mild unsharp mask |
| `DENOISE_BILATERAL_D` / `SIGMA_COLOR` / `SIGMA_SPACE` | `5` / `35.0` / `35.0` | Dense-fog post-dehaze denoising |
| `MSR_SIGMAS` | `(15.0, 80.0, 250.0)` | Optional 3-scale Multi-Scale Retinex |
| `PIPELINE_BLEND_ALPHA` / `SCENE_CUT_MAD` / `MAX_GAIN_DELTA` | `0.7` / `42.0` / `0.08` | Temporal blend, cut reset, gain clamp |

## Results Table Template

Populate from `outputs/benchmark/results.csv` after running `benchmark.py` on your target hardware and test dataset:

| Configuration | PSNR (dB) | SSIM | FPS | Latency (ms) |
| --- | --- | --- | --- | --- |
| Unprocessed (light / moderate / dense / very_dense) | — | — | — | — |
| CLAHE + gamma (light / moderate / dense / very_dense) | — | — | — | — |
| DCP + guided filter (light / moderate / dense / very_dense) | — | — | — | — |
| Adaptive system (light / moderate / dense / very_dense) | — | — | — | — |

## Limitations

- **Physical Visibility Ceiling**: Single-frame optical dehazing cannot reconstruct objects whose signal is completely extinguished by extreme fog (zero-transmission / whiteout conditions).
- **No Depth Sensor**: Atmospheric scattering assumes a smooth vertical depth gradient (or Dark Channel Prior), which can misestimate depth on steep hills, bridges, overhead signs, or nearby vehicles.
- **CPU Performance Bound**: Dense-fog two-pass DCP + guided filtering + bilateral denoising is the primary FPS bottleneck on CPU-only laptops; adaptive scale downsampling helps preserve responsiveness at the cost of fine detail.
- **Night, Glare & Tunnel Scenarios**: Mean brightness flags these scenes so the pipeline avoids over-amplifying noise or headlamp glare, reducing enhancement aggressiveness and setting `low_confidence=True`.
- **Assistive Only**: Not certified for automotive safety-critical operation (no ADAS/control integration).

## Screenshots

| Before / After Comparison | Dehazed Output |
| --- | --- |
| ![Before / After Comparison](assets/demo.png) | ![Dehazed Output](assets/after.png) |
