"""60-second live pipeline performance test.

Runs ``LiveRunner`` against a webcam, video file, or generated synthetic
foggy road video and prints average FPS, 95th-percentile latency, and
dropped frame count.

Usage:
    python3 test_live.py
    python3 test_live.py --source 0 --duration 60 --mode driving
"""

import argparse
from pathlib import Path

import config
import live
import pipeline


def main() -> None:
    parser = argparse.ArgumentParser(description="Run a 60-second live.py stability and latency test.")
    parser.add_argument("--source", default=None, help="Camera index or video path (auto-generates synthetic video if omitted).")
    parser.add_argument("--duration", type=float, default=60.0, help="Test duration in seconds (default: 60).")
    parser.add_argument("--mode", choices=["demo", "driving"], default="demo", help="Display mode.")
    parser.add_argument("--show", action="store_true", help="Show the OpenCV preview window while testing.")
    args = parser.parse_args()

    if args.source is None:
        sample_video = Path("outputs/synthetic_live_test.mp4")
        sample_video.parent.mkdir(parents=True, exist_ok=True)
        pipeline._write_synthetic_test_video(sample_video, num_frames=90)
        source = str(sample_video)
    else:
        source = args.source

    runner = live.LiveRunner(
        source=source,
        mode=args.mode,
        frame_size=config.FRAME_SIZE,
        target_fps=config.TARGET_FPS,
        headless=not args.show,
        loop_video=True,
    )
    print(f"Running live test for {args.duration:.1f}s (source={source}, backend={runner.backend})...")
    stats = runner.run(duration_sec=args.duration)

    print("--- Live Test Summary ---")
    print(f"Processed frames     : {int(stats['processed_frames'])}")
    print(f"Elapsed seconds      : {stats['elapsed_sec']:.2f}")
    print(f"Average FPS          : {stats['avg_fps']:.2f}")
    print(f"95th-pct latency (ms): {stats['p95_latency_ms']:.2f}")
    print(f"Dropped frames       : {int(stats['dropped_frames'])}")
    fps_ok = stats["avg_fps"] >= config.LIVE_FPS_LOW
    lat_ok = stats["p95_latency_ms"] <= 100.0
    print(f"Target check         : FPS>=15 ({'PASS' if fps_ok else 'FAIL'}), p95<=100ms ({'PASS' if lat_ok else 'FAIL'})")


if __name__ == "__main__":
    main()
