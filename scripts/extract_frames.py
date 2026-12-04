#!/usr/bin/env python3
"""Draft extraction of frames from the training clips, one folder per clip.

Sampling rates: docs/training-frame-sampling.md.
Run:  python3 scripts/extract_frames.py        (requires opencv-python)
The train/val split is a separate step. The eval clip is not touched.
"""
import argparse
import csv
import sys
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parent.parent

# Frame sampling interval, seconds.
INTERVAL = {"a": 1.0, "b": 2.0, "c": 0.5, "d": 1.0}


def extract(path, interval, out, name, *, crop_top=0, expected_size=None):
    """Save frames at 0, interval, ...; return manifest rows."""
    cap = cv2.VideoCapture(str(path))
    try:
        fps = cap.get(cv2.CAP_PROP_FPS)
        if not cap.isOpened() or fps <= 0:
            sys.exit(f"Cannot open video: {path}")
        (out / name).mkdir(exist_ok=True)
        rows, i = [], 0
        while cap.grab():
            if i == round(len(rows) * interval * fps):
                ok, frame = cap.retrieve()
                file = f"{name}/{name}_{i:05d}.jpg"
                if not ok:
                    sys.exit(f"Failed to read frame {i} from {path}")
                height, width = frame.shape[:2]
                if expected_size is not None and (width, height) != expected_size:
                    sys.exit(f"{path}: expected resolution {expected_size}, found {(width, height)}")
                if not 0 <= crop_top < height:
                    sys.exit(f"{path}: invalid top edge {crop_top}")
                if not cv2.imwrite(str(out / file), frame[crop_top:],
                                   [cv2.IMWRITE_JPEG_QUALITY, 95]):
                    sys.exit(f"Failed to save {file}")
                rows.append((file, name, i, f"{i / fps:.3f}"))
            i += 1
    finally:
        cap.release()
    if not rows:
        sys.exit(f"No frames in video: {path}")
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--videos", type=Path, default=ROOT / "videos")
    ap.add_argument("--out", type=Path, default=ROOT / "dataset" / "frames")
    args = ap.parse_args()

    # Do not mix with frames from earlier runs.
    if args.out.exists() and any(args.out.iterdir()):
        sys.exit(f"Folder {args.out} is not empty: delete it or pass a different --out")
    paths = {}
    for name in INTERVAL:
        found = sorted(args.videos.glob(f"train_{name}_*.mp4"))
        if len(found) != 1:
            sys.exit(f"Exactly one train_{name}_*.mp4 file is required in {args.videos}")
        paths[name] = found[0]
    args.out.mkdir(parents=True, exist_ok=True)

    rows = []
    for name, path in paths.items():
        new = extract(path, INTERVAL[name], args.out, name)
        rows += new
        print(f"{name.upper()}: {len(new)} frames")

    with open(args.out / "manifest.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(("file", "video", "frame", "time_s"))
        w.writerows(rows)
    print(f"Total: {len(rows)} frames -> {args.out}")


if __name__ == "__main__":
    main()
