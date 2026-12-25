"""Performance and image-quality benchmarking script.

For each synthetic fog level (light, moderate, dense, very_dense), compares:
  - Unprocessed
  - CLAHE+gamma
  - DCP+guided filter
  - Adaptive (Pipeline)

Computes PSNR, SSIM, contrast gain, edge density gain (%), FPS, and per-stage
latencies. Saves ``results.csv``, bar charts PNG, and before/after grid PNGs,
and prints a PASS/FAIL table against:
  - contrast gain >= 1.3x
  - edge gain >= 20%
  - FPS >= 15
  - latency <= 100 ms
"""

import argparse
import csv
from pathlib import Path
import time
from typing import Dict, List, Tuple

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from skimage.metrics import peak_signal_noise_ratio, structural_similarity

import config
import dehaze
import enhancer
import make_fog
import pipeline

TARGET_CONTRAST_GAIN = 1.3
TARGET_EDGE_GAIN_PCT = 20.0
TARGET_MIN_FPS = 15.0
TARGET_MAX_LATENCY_MS = 100.0


def build_reference_road_frame(size: Tuple[int, int] = config.FRAME_SIZE) -> np.ndarray:
    """Create a rich synthetic clear-road BGR image for repeatable benchmarking."""
    w, h = size
    frame = np.zeros((h, w, 3), dtype=np.uint8)
    horizon = int(h * 0.42)

    for y in range(horizon):
        t = y / max(1, horizon - 1)
        frame[y, :] = [int(225 - 35 * t), int(180 - 20 * t), int(125 - 10 * t)]

    frame[horizon:, :] = (72, 74, 78)
    for x in range(0, w, 48):
        top = horizon - 20 - (x % 4) * 12
        cv2.rectangle(frame, (x + 4, top), (x + 38, horizon + 10), (42, 86, 48), -1)
    cv2.line(frame, (int(w * 0.14), h), (int(w * 0.44), horizon), (240, 240, 240), 5)
    cv2.line(frame, (int(w * 0.86), h), (int(w * 0.56), horizon), (240, 240, 240), 5)
    for y in range(horizon + 15, h, 36):
        cv2.line(frame, (w // 2, y), (w // 2, min(h - 1, y + 18)), (90, 200, 240), 4)
    cv2.rectangle(frame, (265, horizon + 20), (375, horizon + 82), (45, 52, 95), -1)
    cv2.rectangle(frame, (275, horizon + 55), (295, horizon + 68), (35, 35, 235), -1)
    cv2.rectangle(frame, (345, horizon + 55), (365, horizon + 68), (35, 35, 235), -1)
    return frame


def rms_contrast(frame: np.ndarray) -> float:
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0
    return float(np.std(gray))


def edge_density(frame: np.ndarray, sigma: float = config.CANNY_SIGMA) -> float:
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    med = float(np.median(gray))
    if med <= 0.0:
        return 0.0
    lo = int(max(0, (1.0 - sigma) * med))
    hi = int(min(255, (1.0 + sigma) * med))
    if hi <= lo:
        hi = min(255, lo + 1)
    edges = cv2.Canny(gray, lo, hi)
    return float(np.count_nonzero(edges) / max(1, edges.size))


def compute_ssim(ref: np.ndarray, test: np.ndarray) -> float:
    try:
        return float(structural_similarity(ref, test, channel_axis=-1, data_range=255))
    except TypeError:
        return float(structural_similarity(ref, test, multichannel=True, data_range=255))


def _save_bar_charts(rows: List[Dict[str, object]], out_path: Path) -> None:
    levels = list(make_fog.FOG_LEVELS.keys())
    methods = ["Unprocessed", "CLAHE+gamma", "DCP+guided filter", "Adaptive"]
    metrics = [
        ("psnr", "PSNR (dB)"),
        ("ssim", "SSIM"),
        ("contrast_gain", "Contrast Gain (x)"),
        ("edge_gain_pct", "Edge Density Gain (%)"),
    ]

    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    x = np.arange(len(levels))
    bar_w = 0.19

    for ax, (key, title) in zip(axes.flat, metrics):
        for idx, method in enumerate(methods):
            vals = [
                next(float(r[key]) for r in rows if r["level"] == lvl and r["method"] == method)
                for lvl in levels
            ]
            ax.bar(x + (idx - 1.5) * bar_w, vals, width=bar_w, label=method)
        ax.set_title(title)
        ax.set_xticks(x)
        ax.set_xticklabels(levels)
        ax.grid(axis="y", alpha=0.25)

    axes[0, 0].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(str(out_path), dpi=130)
    plt.close(fig)


def _save_grid(level: str, outputs: Dict[str, np.ndarray], out_path: Path) -> None:
    tiles = []
    font = cv2.FONT_HERSHEY_SIMPLEX
    for name in ["Unprocessed", "CLAHE+gamma", "DCP+guided filter", "Adaptive"]:
        img = outputs[name].copy()
        cv2.rectangle(img, (0, 0), (img.shape[1], 32), (18, 22, 28), -1)
        cv2.putText(img, f"{level}: {name}", (10, 22), font, 0.58, (245, 248, 252), 1, cv2.LINE_AA)
        tiles.append(img)
    top = np.hstack([tiles[0], tiles[1]])
    bottom = np.hstack([tiles[2], tiles[3]])
    cv2.imwrite(str(out_path), np.vstack([top, bottom]))


def run_benchmark(
    clear_frame: np.ndarray,
    out_dir: Path,
    repeats: int = 5,
) -> List[Dict[str, object]]:
    out_dir.mkdir(parents=True, exist_ok=True)
    rows: List[Dict[str, object]] = []

    base_enhancer = enhancer.Enhancer()
    base_dehazer = dehaze.Dehazer()

    for level, beta in make_fog.FOG_LEVELS.items():
        foggy = make_fog.apply_fog(clear_frame, level_or_beta=beta)
        fog_c = max(rms_contrast(foggy), 1e-6)
        fog_e = max(edge_density(foggy), 1e-6)
        tier = "dense" if level == "very_dense" else level

        method_outputs: Dict[str, np.ndarray] = {}

        for method in ["Unprocessed", "CLAHE+gamma", "DCP+guided filter", "Adaptive"]:
            pipe = pipeline.Pipeline()
            if method == "DCP+guided filter":
                base_dehazer.reset()
            detect_ms_list: List[float] = []
            dehaze_ms_list: List[float] = []
            enhance_ms_list: List[float] = []
            total_ms_list: List[float] = []
            result = foggy

            for _ in range(max(1, repeats)):
                t0 = time.perf_counter()
                if method == "Unprocessed":
                    result = foggy.copy()
                    det_ms = dh_ms = en_ms = 0.0
                elif method == "CLAHE+gamma":
                    t_e = time.perf_counter()
                    tmp = base_enhancer.apply_gamma(foggy, mode="day_fog")
                    result = base_enhancer.apply_clahe(tmp, tier)
                    det_ms = dh_ms = 0.0
                    en_ms = (time.perf_counter() - t_e) * 1000.0
                elif method == "DCP+guided filter":
                    t_d = time.perf_counter()
                    result = base_dehazer.dehaze(foggy, severity=tier)
                    det_ms = en_ms = 0.0
                    dh_ms = (time.perf_counter() - t_d) * 1000.0
                else:
                    result, _, _, _, flags = pipe.process(foggy)
                    st = flags.get("stage_ms", {}) if isinstance(flags, dict) else {}
                    det_ms = float(st.get("detect", 0.0))
                    dh_ms = float(st.get("dehaze", 0.0))
                    en_ms = float(st.get("enhance", 0.0))
                total_ms = (time.perf_counter() - t0) * 1000.0

                detect_ms_list.append(det_ms)
                dehaze_ms_list.append(dh_ms)
                enhance_ms_list.append(en_ms)
                total_ms_list.append(total_ms)

            method_outputs[method] = result
            psnr = float(peak_signal_noise_ratio(clear_frame, result, data_range=255))
            ssim = compute_ssim(clear_frame, result)
            c_gain = rms_contrast(result) / fog_c
            e_gain_pct = ((edge_density(result) - fog_e) / fog_e) * 100.0
            mean_total = float(np.mean(total_ms_list))
            fps = 1000.0 / max(mean_total, 1e-6)

            passed = (
                c_gain >= TARGET_CONTRAST_GAIN
                and e_gain_pct >= TARGET_EDGE_GAIN_PCT
                and fps >= TARGET_MIN_FPS
                and mean_total <= TARGET_MAX_LATENCY_MS
            )

            rows.append(
                {
                    "level": level,
                    "beta": beta,
                    "method": method,
                    "psnr": round(psnr, 2),
                    "ssim": round(ssim, 4),
                    "contrast_gain": round(c_gain, 3),
                    "edge_gain_pct": round(e_gain_pct, 2),
                    "fps": round(fps, 2),
                    "detect_ms": round(float(np.mean(detect_ms_list)), 2),
                    "dehaze_ms": round(float(np.mean(dehaze_ms_list)), 2),
                    "enhance_ms": round(float(np.mean(enhance_ms_list)), 2),
                    "total_ms": round(mean_total, 2),
                    "status": "PASS" if passed else "FAIL",
                }
            )

        _save_grid(level, method_outputs, out_dir / f"grid_{level}.png")

    csv_path = out_dir / "results.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    _save_bar_charts(rows, out_dir / "metrics_bar_charts.png")
    return rows


def print_pass_fail_table(rows: List[Dict[str, object]]) -> None:
    header = (
        f"{'Level':<11} {'Method':<18} {'PSNR':>6} {'SSIM':>6} "
        f"{'C.Gain':>7} {'E.Gain%':>8} {'FPS':>7} {'Lat(ms)':>8} {'Check':>6}"
    )
    print(header)
    print("-" * len(header))
    for r in rows:
        print(
            f"{str(r['level']):<11} {str(r['method']):<18} {float(r['psnr']):6.2f} "
            f"{float(r['ssim']):6.4f} {float(r['contrast_gain']):6.2f}x "
            f"{float(r['edge_gain_pct']):7.1f}% {float(r['fps']):7.1f} "
            f"{float(r['total_ms']):8.2f} {str(r['status']):>6}"
        )
    print(
        "\nTargets: contrast gain >= 1.3x | edge gain >= 20% | FPS >= 15 | latency <= 100 ms"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark dehazing methods across fog levels.")
    parser.add_argument("--image", default=None, help="Optional clear-road reference image path.")
    parser.add_argument("--out", default="outputs/benchmark", help="Directory for CSV and PNG outputs.")
    parser.add_argument("--repeats", type=int, default=5, help="Timing iterations per method/level.")
    args = parser.parse_args()

    if args.image:
        frame = cv2.imread(args.image)
        if frame is None:
            raise FileNotFoundError(f"Could not read reference image: {args.image}")
        clear_frame = cv2.resize(frame, config.FRAME_SIZE, interpolation=cv2.INTER_AREA)
    else:
        clear_frame = build_reference_road_frame()

    rows = run_benchmark(clear_frame, Path(args.out), repeats=args.repeats)
    print_pass_fail_table(rows)
    print(f"\nSaved results.csv, metrics_bar_charts.png, and grid_*.png to {args.out}")


if __name__ == "__main__":
    main()
