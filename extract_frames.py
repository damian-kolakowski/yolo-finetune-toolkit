#!/usr/bin/env python3
"""
Extract frames from a video file at a given interval.

Usage:
    python3 extract_frames.py <video_file> [--interval SECS] [--output DIR] [--quality 1-31]

Examples:
    python3 extract_frames.py match.mp4
    python3 extract_frames.py match.mp4 --interval 2 --output frames/
    python3 extract_frames.py match.mp4 --interval 10 --quality 3
"""

import argparse
import subprocess
import sys
from pathlib import Path


def extract(video_path: Path, interval: int, output_dir: Path, quality: int) -> None:
    if not video_path.exists():
        print(f"Error: file not found: {video_path}", file=sys.stderr)
        sys.exit(1)

    output_dir.mkdir(parents=True, exist_ok=True)

    # probe total duration for progress display
    probe = subprocess.run(
        [
            "ffprobe", "-v", "error",
            "-show_entries", "format=duration",
            "-of", "default=noprint_wrappers=1:nokey=1",
            str(video_path),
        ],
        capture_output=True, text=True,
    )
    duration = float(probe.stdout.strip()) if probe.stdout.strip() else None
    expected = int(duration / interval) + 1 if duration else "?"
    print(f"Video : {video_path.name}")
    print(f"Output: {output_dir.resolve()}")
    print(f"Every : {interval}s  (~{expected} frames)")
    print()

    result = subprocess.run(
        [
            "ffmpeg", "-i", str(video_path),
            "-vf", f"fps=1/{interval}",
            "-q:v", str(quality),
            str(output_dir / "frame_%04d.jpg"),
        ],
        stderr=subprocess.PIPE, text=True,
    )

    if result.returncode != 0:
        print("ffmpeg error:", file=sys.stderr)
        print(result.stderr, file=sys.stderr)
        sys.exit(1)

    frames = sorted(output_dir.glob("frame_*.jpg"))
    print(f"Extracted {len(frames)} frames → {output_dir.resolve()}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Extract frames from a video file.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument("video", type=Path, help="Input video file")
    parser.add_argument("--interval", type=int, default=5, metavar="SECS",
                        help="Seconds between frames (default: 5)")
    parser.add_argument("--output", type=Path, default=None, metavar="DIR",
                        help="Output directory (default: <video_name>_frames/)")
    parser.add_argument("--quality", type=int, default=2, metavar="1-31",
                        help="JPEG quality, 1=best 31=worst (default: 2)")

    args = parser.parse_args()

    out = args.output or args.video.parent / f"{args.video.stem}_frames"
    extract(args.video, args.interval, out, max(1, min(31, args.quality)))


if __name__ == "__main__":
    main()
