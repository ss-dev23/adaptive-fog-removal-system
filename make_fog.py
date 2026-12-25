"""Synthetic fog generator using the Koschmieder atmospheric scattering model.

Applies:
    I = J * t + A * (1 - t),    t = exp(-beta * d)

with a vertical depth gradient ``d`` (top far, bottom near). Supported fog
levels:
    - light      : beta = 0.005
    - moderate   : beta = 0.01
    - dense      : beta = 0.02
    - very_dense : beta = 0.04

CLI accepts either a folder of images or a single video file.
"""

import argparse
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union

import cv2
import numpy as np

import config

FOG_LEVELS: Dict[str, float] = {
    "light": 0.005,
    "moderate": 0.01,
    "dense": 0.02,
    "very_dense": 0.04,
}

IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}
DEFAULT_AIRLIGHT: Tuple[int, int, int] = (220, 224, 228)


def build_depth_map(
    height: int,
    width: int,
    d_far: float = 120.0,
    d_near: float = 5.0,
) -> np.ndarray:
    """Create a depth gradient map (top far, bottom near) as float32."""
    col = np.linspace(float(d_far), float(d_near), max(1, int(height)), dtype=np.float32)
    return np.repeat(col[:, np.newaxis], max(1, int(width)), axis=1)


def resolve_beta(level_or_beta: Union[str, float]) -> float:
    """Resolve a named fog level or numeric beta coefficient to float."""
    if isinstance(level_or_beta, (int, float)):
        return max(0.0, float(level_or_beta))
    key = str(level_or_beta).strip().lower().replace(" ", "_").replace("-", "_")
    if key in FOG_LEVELS:
        return FOG_LEVELS[key]
    return max(0.0, float(key))


def apply_fog(
    image: np.ndarray,
    level_or_beta: Union[str, float] = "moderate",
    airlight: Tuple[int, int, int] = DEFAULT_AIRLIGHT,
    d_far: float = 120.0,
    d_near: float = 5.0,
    depth_map: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Apply atmospheric scattering ``I = J*t + A*(1-t)`` to a BGR image."""
    if image is None or image.size == 0 or image.ndim != 3:
        raise ValueError("Expected a non-empty HxWx3 BGR image.")

    beta = resolve_beta(level_or_beta)
    h, w = image.shape[:2]
    d = build_depth_map(h, w, d_far=d_far, d_near=d_near) if depth_map is None else depth_map

    t = np.exp(-beta * d).astype(np.float32)[..., np.newaxis]
    a = np.array(airlight, dtype=np.float32).reshape(1, 1, 3)
    j = image[:, :, :3].astype(np.float32)

    foggy = j * t + a * (1.0 - t)
    return np.clip(np.round(foggy), 0, 255).astype(np.uint8)


def process_image_folder(
    input_dir: Path,
    output_dir: Path,
    levels: List[str],
    airlight: Tuple[int, int, int] = DEFAULT_AIRLIGHT,
) -> int:
    """Generate foggy copies of all images in ``input_dir``."""
    images = sorted(p for p in input_dir.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTS)
    if not images:
        raise FileNotFoundError(f"No supported images found in: {input_dir}")

    output_dir.mkdir(parents=True, exist_ok=True)
    written = 0
    for img_path in images:
        frame = cv2.imread(str(img_path))
        if frame is None:
            continue
        for level in levels:
            foggy = apply_fog(frame, level_or_beta=level, airlight=airlight)
            level_dir = output_dir / level
            level_dir.mkdir(parents=True, exist_ok=True)
            out_path = level_dir / f"{img_path.stem}_{level}.png"
            cv2.imwrite(str(out_path), foggy)
            written += 1
    return written


def process_video(
    video_path: Path,
    output_dir: Path,
    levels: List[str],
    airlight: Tuple[int, int, int] = DEFAULT_AIRLIGHT,
) -> List[Path]:
    """Generate foggy video outputs for each requested level."""
    output_dir.mkdir(parents=True, exist_ok=True)
    saved_paths: List[Path] = []
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")

    for level in levels:
        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            raise FileNotFoundError(f"Could not open video: {video_path}")

        fps = cap.get(cv2.CAP_PROP_FPS) or float(config.TARGET_FPS)
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)) or config.FRAME_SIZE[0]
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) or config.FRAME_SIZE[1]
        depth = build_depth_map(height, width)

        out_path = output_dir / f"{video_path.stem}_{level}.mp4"
        writer = cv2.VideoWriter(str(out_path), fourcc, fps, (width, height))
        try:
            while True:
                ok, frame = cap.read()
                if not ok or frame is None:
                    break
                foggy = apply_fog(frame, level_or_beta=level, airlight=airlight, depth_map=depth)
                writer.write(foggy)
        finally:
            cap.release()
            writer.release()
        saved_paths.append(out_path)
    return saved_paths


def main() -> None:
    parser = argparse.ArgumentParser(description="Synthetic fog generator (Koschmieder model).")
    parser.add_argument("--input", required=True, help="Path to an image folder or a video file.")
    parser.add_argument("--out", default="outputs/synthetic_fog", help="Output directory.")
    parser.add_argument(
        "--level",
        default="all",
        choices=["all", "light", "moderate", "dense", "very_dense"],
        help="Fog density level (beta: 0.005, 0.01, 0.02, 0.04).",
    )
    parser.add_argument(
        "--airlight",
        type=int,
        nargs=3,
        default=list(DEFAULT_AIRLIGHT),
        metavar=("B", "G", "R"),
        help="Atmospheric light BGR values (default: 220 224 228).",
    )
    args = parser.parse_args()

    in_path = Path(args.input)
    out_dir = Path(args.out)
    levels = list(FOG_LEVELS.keys()) if args.level == "all" else [args.level]
    airlight = (int(args.airlight[0]), int(args.airlight[1]), int(args.airlight[2]))

    if in_path.is_dir():
        count = process_image_folder(in_path, out_dir, levels, airlight=airlight)
        print(f"Generated {count} foggy images in {out_dir}")
    elif in_path.is_file():
        outputs = process_video(in_path, out_dir, levels, airlight=airlight)
        print(f"Generated {len(outputs)} foggy video(s): {[str(p) for p in outputs]}")
    else:
        raise FileNotFoundError(f"Input path does not exist: {in_path}")


if __name__ == "__main__":
    main()
