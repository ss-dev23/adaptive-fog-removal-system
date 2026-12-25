"""Test script for Dehazer that saves before, after, and side-by-side PNGs.

Usage:
    python3 test_dehaze.py
    python3 test_dehaze.py path/to/foggy.jpg --severity dense --out-dir outputs
"""

import argparse
from pathlib import Path

import cv2
import numpy as np

import config
import dehaze


def _build_synthetic_dense_fog_frame(
    size: tuple = config.FRAME_SIZE,
) -> np.ndarray:
    """Create a synthetic foggy road scene with sky band and bright headlamps."""
    width, height = size
    clean = np.zeros((height, width, 3), dtype=np.uint8)

    # Clear blue-gray sky in upper region
    horizon = int(height * 0.42)
    for y in range(horizon):
        t = y / max(1, horizon - 1)
        clean[y, :] = [int(215 - 30 * t), int(185 - 20 * t), int(145 - 10 * t)]

    # Asphalt road surface
    clean[horizon:, :] = (70, 72, 76)

    # Distant trees / roadside buildings for visible edge contrast recovery
    for x in range(0, width, 64):
        top = horizon - 28 - (x % 3) * 14
        cv2.rectangle(clean, (x + 6, top), (x + 48, horizon + 6), (48, 76, 52), -1)

    # Lane markings
    cv2.line(clean, (int(width * 0.16), height), (int(width * 0.45), horizon), (235, 235, 235), 5)
    cv2.line(clean, (int(width * 0.84), height), (int(width * 0.55), horizon), (235, 235, 235), 5)
    cv2.line(clean, (width // 2, height), (width // 2, horizon + 20), (140, 210, 235), 3)

    # Ahead vehicle silhouette with tail lights
    cv2.rectangle(clean, (275, horizon + 18), (365, horizon + 72), (55, 60, 85), -1)
    cv2.rectangle(clean, (282, horizon + 48), (298, horizon + 58), (40, 40, 230), -1)
    cv2.rectangle(clean, (342, horizon + 48), (358, horizon + 58), (40, 40, 230), -1)

    # Depth-dependent synthetic dense fog using Koschmieder scattering
    depth = np.ones((height, width), dtype=np.float32)
    ys = np.linspace(1.0, 0.25, height - horizon, dtype=np.float32)[:, None]
    depth[horizon:, :] = ys
    beta = 2.6
    transmission = np.exp(-beta * depth)[..., np.newaxis]
    atm_light = np.array([220.0, 224.0, 228.0], dtype=np.float32).reshape(1, 1, 3)

    foggy = clean.astype(np.float32) * transmission + atm_light * (1.0 - transmission)
    foggy = np.clip(foggy, 0, 255).astype(np.uint8)

    # Inject two saturated oncoming headlamp glare spots (excluded from A estimation)
    cv2.circle(foggy, (190, horizon + 34), 10, (255, 255, 255), -1)
    cv2.circle(foggy, (226, horizon + 34), 10, (255, 255, 255), -1)

    return foggy


def main() -> None:
    parser = argparse.ArgumentParser(description="Save before/after dehazing PNGs.")
    parser.add_argument("image", nargs="?", default=None, help="Optional input image path.")
    parser.add_argument(
        "--severity",
        default="dense",
        choices=["light", "moderate", "dense"],
        help="Fog severity tier for Dehazer.",
    )
    parser.add_argument("--out-dir", default="outputs", help="Directory for output PNGs.")
    args = parser.parse_args()

    if args.image is not None:
        frame = cv2.imread(args.image)
        if frame is None:
            raise FileNotFoundError(f"Could not read image: {args.image}")
    else:
        frame = _build_synthetic_dense_fog_frame()

    dehazer = dehaze.Dehazer()
    output = dehazer.dehaze(frame, severity=args.severity)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    before_path = out_dir / "before.png"
    after_path = out_dir / "after.png"
    compare_path = out_dir / "comparison.png"

    cv2.imwrite(str(before_path), frame)
    cv2.imwrite(str(after_path), output)
    cv2.imwrite(str(compare_path), np.hstack([frame, output]))

    print(f"severity  : {args.severity}")
    print(f"A estimate: {[round(float(v), 2) for v in dehazer.last_a]}")
    print(f"mean t    : {dehazer.last_t_mean:.4f}")
    print(f"sky ratio : {dehazer.last_sky_ratio:.4f}")
    print(f"saved     : {before_path}, {after_path}, {compare_path}")


if __name__ == "__main__":
    main()
