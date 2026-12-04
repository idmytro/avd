#!/usr/bin/env python3
"""Recreate the reviewed A–D frame layout from extracted JPEGs and split manifests."""
import argparse
import csv
import json
from pathlib import Path
from shutil import copyfile
from tempfile import TemporaryDirectory

import cv2
import numpy as np

from prepare_training import ROOT


def rows(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def write_frame(source, recipe, target):
    if not recipe or (recipe["video"] == "c" and recipe["split"] == "train"):
        copyfile(source, target)
        return
    image = cv2.imread(str(source))
    x, y, w, h = (int(recipe[f"crop_{key}"]) for key in ("x", "y", "width", "height"))
    if image is None or not (0 <= x < x + w <= image.shape[1] and 0 <= y < y + h <= image.shape[0]):
        raise ValueError(f"Invalid source image or crop for {target.name}")
    if recipe.get("mask_polygon"):
        polygon = np.asarray(json.loads(recipe["mask_polygon"]), dtype=np.int32)
        color = tuple(bytes.fromhex(recipe["mask_fill"].removeprefix("#")))[::-1]
        if recipe.get("mask_mode", "exclude") == "keep":
            keep = cv2.fillPoly(np.zeros(image.shape[:2], dtype=np.uint8), [polygon], 1)
            image[keep == 0] = color
        else:
            cv2.fillPoly(image, [polygon], color)
    if not cv2.imwrite(str(target), image[y:y + h, x:x + w], [cv2.IMWRITE_JPEG_QUALITY, 95]):
        raise OSError(f"Cannot write {target}")


def build(frames, output):
    recipes = {row["file"]: row for clip in "acd" for row in rows(ROOT / f"splits/{clip}.csv")
               if row["split"] in {"train", "val"}}
    manifest = rows(ROOT / "splits/annotation.csv")
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix="annotation-frames-", dir=output.parent) as temp:
        staged = Path(temp) / "annotation"
        for split in ("train", "val"):
            (staged / split).mkdir(parents=True)
        for row in manifest:
            prepared = row["prepared_file"]
            recipe = recipes[prepared] if row["video"] != "b" else None
            repo_source = Path(recipe["source_file"] if recipe else prepared)
            source = frames / repo_source.relative_to("dataset/frames")
            target = staged / Path(row["file"]).relative_to("dataset/annotation")
            write_frame(source, recipe, target)
        staged.rename(output)
    print(f"Reconstructed {len(manifest)} training and validation frames in {output}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--frames", type=Path, default=ROOT / "dataset/frames")
    parser.add_argument("--out", type=Path, default=ROOT / "dataset/annotation")
    args = parser.parse_args()
    if args.out.exists():
        parser.error(f"{args.out} already exists. Use a new --out path.")
    cv2.setNumThreads(1)
    build(args.frames, args.out.resolve())


if __name__ == "__main__":
    main()
