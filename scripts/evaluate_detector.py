#!/usr/bin/env python3
"""Run a frozen YOLO-FastestV2 checkpoint and optionally score reviewed frames."""
import argparse
import csv
import hashlib
import json
from collections import Counter, defaultdict
from math import hypot, radians, tan
from pathlib import Path

import cv2
import torch

import fastestv2
from extract_eval_frames import CLIPS
from prepare_training import ROOT, grid, tile_record, validate_boxes
from train_detector import DEFAULT_UPSTREAM, collate, match_frame, metrics, predict_validation

DIAGONAL_FOV = 80.0
REFERENCE_WIDTH_M = 1.8
BANDS = ("0-200", "200-400", ">400")
DURATION_S = {"eval1": 30.60, "eval2": 10.76}
LABEL_PREFIX = "dataset/eval/frames"


def load_frames(frames_dir, labels_path):
    labels = json.loads(labels_path.read_text()) if labels_path is not None else None
    frames = {}
    with (frames_dir / "manifest.csv").open(newline="") as stream:
        for row in csv.DictReader(stream):
            name, video = row["file"], row["video"]
            _, (source_width, source_height), crop_top = CLIPS[video]
            crop = tuple(int(row[key]) for key in ("crop_x", "crop_y", "crop_width", "crop_height"))
            if name in frames or crop != (0, crop_top, source_width, source_height - crop_top):
                raise ValueError(f"Unexpected duplicate frame or crop: {name}")
            label_key = f"{LABEL_PREFIX}/{name}"
            entry = labels[label_key] if labels is not None else {"vehicle": [], "ignore": []}
            validate_boxes(entry, crop[2], crop[3], label_key)
            frames[name] = {
                "video": video, "time_s": float(row["time_s"]),
                "width": crop[2], "height": crop[3], "crop_y": crop_top,
                "source_height": source_height, "boxes": entry["vehicle"], "ignore": entry["ignore"],
            }
    if labels is not None and set(labels) != {f"{LABEL_PREFIX}/{name}" for name in frames}:
        raise ValueError("The eval manifest and reviewed labels must cover the same frames")
    if {frame["video"] for frame in frames.values()} != set(CLIPS):
        raise ValueError("Expected both held-out clips")
    return frames


def tile_batches(frames_dir, frames, size, large_size, batch_size):
    batch = []
    for name, frame in frames.items():
        image = cv2.imread(str(frames_dir / name))
        width, height = frame["width"], frame["height"]
        if image is None or image.shape[:2] != (height, width):
            raise ValueError(f"{name}: expected a {width} × {height} image")
        windows = grid(width, height, size)
        if large_size != size and max(width, height) > size:
            windows += grid(width, height, large_size)
        for window in windows:
            tile, record = tile_record(image, window, [], [], size)
            batch.append((torch.from_numpy(tile).permute(2, 0, 1), {**record, "frame": name}))
            if len(batch) == batch_size:
                yield collate(batch)
                batch = []
    if batch:
        yield collate(batch)


def distance_m(box, frame):
    x1, y1, x2, y2 = box
    width, height = frame["width"], frame["source_height"]
    focal = hypot(width, height) / (2 * tan(radians(DIAGONAL_FOV / 2)))
    dx = (x1 + x2 - width) / 2
    dy = (y1 + y2 - height) / 2 + frame["crop_y"]
    return REFERENCE_WIDTH_M * hypot(focal, dx, dy) / min(x2 - x1, y2 - y1)


def band_for(box, frame):
    distance = distance_m(box, frame)
    if distance < 200:
        return BANDS[0]
    return BANDS[1] if distance <= 400 else BANDS[2]


def summarize(detections, ground_truth, duration_s, threshold):
    tp = sum(matched for score, matched in detections if score >= threshold)
    fp = sum(not matched for score, matched in detections if score >= threshold)
    return {
        "gt": ground_truth, "tp": tp, "fp": fp, "fn": ground_truth - tp,
        "detection_rate": tp / ground_truth if ground_truth else None,
        "precision": tp / (tp + fp) if tp + fp else None,
        "false_alarms_per_min": fp * 60 / duration_s,
        "ap50": metrics(detections, ground_truth, threshold)["ap50"] if ground_truth else None,
    }


def evaluate(predictions, frames, threshold):
    counts = defaultdict(Counter)
    detections = defaultdict(lambda: defaultdict(list))
    for name, (boxes, scores) in predictions.items():
        frame = frames[name]
        video = frame["video"]
        target_bands = [band_for(box, frame) for box in frame["boxes"]]
        counts[video].update(target_bands)
        for index, target in match_frame(boxes, scores, frame):
            band = band_for(boxes[index].tolist(), frame) if target is None else target_bands[target]
            detections[video][band].append((float(scores[index]), target is not None))

    results = {}
    for scope, videos in [(name, [name]) for name in CLIPS] + [("combined", list(CLIPS))]:
        duration_s = sum(DURATION_S[video] for video in videos)
        result = {"duration_s": duration_s, "bands": {}}
        combined_scores, combined_gt = [], 0
        for band in BANDS[:2]:
            scored = [item for video in videos for item in detections[video][band]]
            gt = sum(counts[video][band] for video in videos)
            result["bands"][band] = summarize(scored, gt, duration_s, threshold)
            combined_scores.extend(scored)
            combined_gt += gt
        result["gt_over_400m"] = sum(counts[video][BANDS[2]] for video in videos)
        result["map50"] = summarize(combined_scores, combined_gt, duration_s, threshold)["ap50"]
        results[scope] = result
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--frames", type=Path, default=ROOT / LABEL_PREFIX)
    parser.add_argument("--labels", type=Path, default=ROOT / "labels/eval_reviewed.json")
    parser.add_argument("--predictions-only", action="store_true", help="export operating-point detections without frame metrics")
    parser.add_argument("--upstream", type=Path, default=DEFAULT_UPSTREAM)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    if args.out.exists():
        parser.error(f"{args.out} already exists. Use a new --out path.")

    frames = load_frames(args.frames, None if args.predictions_only else args.labels)
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    if checkpoint["upstream_revision"] != fastestv2.UPSTREAM_REVISION:
        raise ValueError("Checkpoint requires a different upstream model revision")
    device = torch.device(args.device)
    cv2.setNumThreads(1)
    model = fastestv2.load_model(args.upstream.resolve(), "scratch").to(device)
    model.load_state_dict(checkpoint["model"])
    parameters = sum(parameter.numel() for parameter in model.parameters())
    if parameters >= 500_000:
        raise ValueError(f"Detector exceeds the parameter limit: {parameters}")

    manifest = {key: checkpoint[key] for key in ("anchors", "size", "large_size")}
    manifest["frames"] = frames
    batches = tile_batches(args.frames, frames, manifest["size"], manifest["large_size"], checkpoint["batch"])
    threshold = checkpoint["val"]["threshold"]
    print(f"Evaluating {len(frames)} frames at confidence {threshold:.6f} on {device}", flush=True)
    predictions = predict_validation(model, batches, manifest, device)
    report = {
        "checkpoint": str(args.checkpoint), "epoch": checkpoint["epoch"], "init": checkpoint["init"],
        "checkpoint_sha256": hashlib.sha256(args.checkpoint.read_bytes()).hexdigest(),
        "parameters": parameters, "frames": dict(Counter(frame["video"] for frame in frames.values())),
        "confidence_threshold": threshold, "match_iou": 0.5,
        "diagonal_fov_deg": DIAGONAL_FOV, "reference_width_m": REFERENCE_WIDTH_M,
    }
    if args.predictions_only:
        predictions = {name: (boxes[scores >= threshold], scores[scores >= threshold])
                       for name, (boxes, scores) in predictions.items()}
    else:
        report["results"] = evaluate(predictions, frames, threshold)
    predictions_json = {
        name: {"time_s": frames[name]["time_s"], "boxes": boxes.tolist(), "scores": scores.tolist()}
        for name, (boxes, scores) in predictions.items()
    }
    args.out.mkdir(parents=True, exist_ok=False)
    (args.out / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    (args.out / "predictions.json").write_text(json.dumps(predictions_json, separators=(",", ":")) + "\n")
    print(f"Report and predictions written to {args.out}")


if __name__ == "__main__":
    main()
