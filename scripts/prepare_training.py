#!/usr/bin/env python3
"""Build a one-class tile dataset from the reviewed A–D annotations."""
import argparse
import csv
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_OUTPUT = ROOT / "dataset/training"


def starts(length, size):
    last = max(0, length - size)
    return sorted(set(range(0, last + 1, size * 3 // 4)) | {last})


def grid(width, height, size):
    return [(x, y, size) for y in starts(height, size) for x in starts(width, size)]


def intersection(box, window):
    x, y, size = window
    left, top = max(x, box[0]), max(y, box[1])
    right, bottom = min(x + size, box[2]), min(y + size, box[3])
    if left < right and top < bottom:
        return left, top, right, bottom
    return None


def contains(window, box):
    return intersection(box, window) == tuple(box)


def centered_window(box, width, height, size):
    x1, y1, x2, y2 = box
    x = min(max(0, (x1 + x2 - size) // 2), max(0, width - size))
    y = min(max(0, (y1 + y2 - size) // 2), max(0, height - size))
    return x, y, size


def train_windows(width, height, boxes, ignored, size, large_size):
    normal = grid(width, height, size)
    windows = [window for window in normal if any(contains(window, b) for b in boxes)]
    negative = next(
        (window for window in normal
         if not any(intersection(b, window) for b in boxes + ignored)),
        None,
    )
    if negative is not None:
        windows.append(negative)
    for box in boxes:
        if not any(contains(window, box) for window in windows):
            side = max(box[2] - box[0], box[3] - box[1])
            windows.append(centered_window(box, width, height, size if side <= size else large_size))
    return list(dict.fromkeys(windows))


def tile_record(image, window, boxes, ignored, size):
    x, y, source_size = window
    pixels = image[y:y + source_size, x:x + source_size]
    h, w = pixels.shape[:2]
    scale = size / source_size
    canvas = np.full((source_size, source_size, 3), 114, dtype=np.uint8)
    canvas[:h, :w] = pixels
    if source_size != size:
        canvas = cv2.resize(canvas, (size, size), interpolation=cv2.INTER_AREA)

    def local(box):
        x1, y1, x2, y2 = box
        return [(x1 - x) * scale, (y1 - y) * scale, (x2 - x) * scale, (y2 - y) * scale]

    targets = [local(box) for box in boxes if contains(window, box)]
    excluded = [box for box in ignored]
    excluded.extend(box for box in boxes if not contains(window, box))
    ignore = [local(clipped) for box in excluded if (clipped := intersection(box, window))]
    return canvas, {
        "x": x, "y": y, "scale": scale,
        "width": w * scale, "height": h * scale,
        "boxes": targets, "ignore": ignore,
    }


def fit_anchors(box_sizes):
    sizes = np.asarray(box_sizes, dtype=np.float32)
    logs = np.log(sizes)
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 100, 0.0001)
    cv2.setRNGSeed(7)
    _, _, centroids = cv2.kmeans(logs, 6, None, criteria, 12, cv2.KMEANS_PP_CENTERS)
    anchors = sorted(np.exp(centroids).tolist(), key=lambda wh: wh[0] * wh[1])
    ratios = sizes[:, None, :] / np.asarray(anchors)[None, :, :]
    matched = (np.maximum(ratios, 1 / ratios).max(axis=2) < 2).any(axis=1)
    return anchors, float(matched.mean())


def validate_boxes(entry, width, height, key):
    for kind in ("vehicle", "ignore"):
        for box in entry[kind]:
            x1, y1, x2, y2 = box
            if not (0 <= x1 < x2 <= width and 0 <= y1 < y2 <= height):
                raise ValueError(f"{key}: invalid {kind} rectangle {box}")


def build(output, size):
    with (ROOT / "splits/annotation.csv").open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    labels = json.loads((ROOT / "labels/reviewed.json").read_text())
    if set(labels) != {row["file"] for row in rows} or len(labels) != len(rows):
        raise ValueError("Reviewed frames and annotation manifest differ")
    if any(row["video"] not in "abcd" or row["split"] not in ("train", "val") for row in rows):
        raise ValueError("Expected A–D train/val only")
    largest = max(
        max(x2 - x1, y2 - y1) for row in rows if row["split"] == "train"
        for x1, y1, x2, y2 in labels[row["file"]]["vehicle"]
    )
    large_size = max(size, 32 * math.ceil((largest + 32) / 32)) if largest > size else size
    manifest = {"size": size, "large_size": large_size, "frames": {}, "train": [], "val": []}
    box_sizes = []
    for split in ("train", "val"):
        (output / split).mkdir()
    for row in rows:
        key, split = row["file"], row["split"]
        image = cv2.imread(str(ROOT / key))
        if image is None:
            raise ValueError(f"Cannot read {key}")
        height, width = image.shape[:2]
        entry = labels[key]
        validate_boxes(entry, width, height, key)
        boxes, ignore = entry["vehicle"], entry["ignore"]
        manifest["frames"][key] = {
            "video": row["video"], "width": width, "height": height,
            "boxes": boxes, "ignore": ignore,
        }
        if split == "train":
            windows = train_windows(width, height, boxes, ignore, size, large_size)
            for box in boxes:
                # Count each annotation once, at its largest available training scale.
                source_side = min(window[2] for window in windows if contains(window, box))
                scale = size / source_side
                box_sizes.append([(box[2] - box[0]) * scale, (box[3] - box[1]) * scale])
        else:
            windows = grid(width, height, size)
            if large_size != size and max(width, height) > size:
                windows += grid(width, height, large_size)
        for index, window in enumerate(windows):
            tile, record = tile_record(image, window, boxes, ignore, size)
            file = f"{split}/{Path(key).stem}_{index:03d}.jpg"
            if not cv2.imwrite(str(output / file), tile, [cv2.IMWRITE_JPEG_QUALITY, 95]):
                raise OSError(f"Cannot write {file}")
            manifest[split].append({**record, "frame": key, "file": file})
    manifest["anchors"], manifest["anchor_coverage"] = fit_anchors(box_sizes)
    (output / "manifest.json").write_text(json.dumps(manifest, separators=(",", ":")) + "\n")
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--size", type=int, default=640)
    args = parser.parse_args()
    if args.size < 32 or args.size % 32:
        parser.error("--size must be a positive multiple of 32")
    output = args.out.resolve()
    if output.exists():
        parser.error(f"{output} already exists. Use a new --out path.")
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix="prepare-", dir=output.parent) as temp:
        staged = Path(temp) / "training"
        staged.mkdir()
        manifest = build(staged, args.size)
        staged.rename(output)
    print(f"{output}: {len(manifest['train'])} train tiles, {len(manifest['val'])} val tiles")
    print(f"Positive anchor coverage: {manifest['anchor_coverage']:.1%}")


if __name__ == "__main__":
    main()
