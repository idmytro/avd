#!/usr/bin/env python3
"""Prepare frames of the two final evaluation clips at 2 or 10 frames/s."""
import argparse
import csv
import json
import os
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

from extract_frames import ROOT, extract

CLIPS = {
    "eval1": ("eval_2160x3840_30fps.mp4", (2160, 3840), 0),
    "eval2": ("eval_2_12901124_3840x2160.mp4", (3840, 2160), 1080),
}


def frame_times(source):
    result = subprocess.run([
        "ffprobe", "-v", "error", "-select_streams", "v:0", "-show_frames",
        "-show_entries", "frame=best_effort_timestamp_time", "-of", "json", str(source),
    ], check=True, capture_output=True, text=True)
    timestamps = [float(frame["best_effort_timestamp_time"]) for frame in json.loads(result.stdout)["frames"]]
    if not timestamps or any(a >= b for a, b in zip(timestamps, timestamps[1:])):
        raise ValueError(f"Failed to get increasing timestamps from {source}")
    return timestamps


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--videos", type=Path, default=ROOT / "videos")
    parser.add_argument("--out", type=Path, default=ROOT / "dataset" / "eval" / "frames")
    parser.add_argument("--fps", type=int, choices=(2, 10), default=2)
    args = parser.parse_args()
    target = args.out.resolve()
    if target.exists():
        parser.error(f"Path {target} already exists. Pass a different --out.")
    for filename, _, _ in CLIPS.values():
        if not (args.videos / filename).is_file():
            parser.error(f"Source clip not found: {args.videos / filename}")

    target.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix="extract-eval-", dir=target.parent) as temp:
        staged = Path(temp) / "frames"
        staged.mkdir()
        with (staged / "manifest.csv").open("w", newline="") as stream:
            writer = csv.writer(stream, lineterminator="\n")
            writer.writerow((
                "file", "video", "frame", "time_s", "target_time_s", "source_file",
                "crop_x", "crop_y", "crop_width", "crop_height",
            ))
            for name, (filename, size, crop_top) in CLIPS.items():
                source = (args.videos / filename).resolve()
                times = frame_times(source)
                rows = extract(source, 1 / args.fps, staged, name,
                               crop_top=crop_top, expected_size=size)
                source_file = Path(os.path.relpath(source, ROOT)).as_posix()
                width, height = size
                for index, (file, clip, frame, _) in enumerate(rows):
                    writer.writerow((file, clip, frame, f"{times[frame]:.6f}", f"{index / args.fps:.3f}", source_file,
                                     0, crop_top, width, height - crop_top))
                print(f"{name}: {len(rows)} frames")
        staged.rename(target)
    print(f"Frames and manifest saved to {target}")


if __name__ == "__main__":
    main()
