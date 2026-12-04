#!/usr/bin/env python3
"""Render GT/prediction comparisons and a 10 fps demo from saved eval runs."""
import argparse
import json
import subprocess
from pathlib import Path

import cv2
import numpy as np

from evaluate_detector import LABEL_PREFIX, load_frames
from prepare_training import ROOT

PREDICTION = (40, 166, 255)
GROUND_TRUTH = (85, 235, 137)
IGNORE = (155, 155, 155)
EXAMPLES = {"eval1": (9, 24), "eval2": (4, 12)}
DEMO_WINDOWS = {"eval1": (3.5, 9.5), "eval2": (0.0, 6.0)}


def load_image(path):
    image = cv2.imread(str(path))
    if image is None:
        raise ValueError(f"Cannot read image: {path}")
    return image


def label(canvas, text, x, y, color=(235, 237, 241), size=0.56):
    cv2.putText(canvas, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, size, color, 1, cv2.LINE_AA)


def view(image, boxes, limit_w, limit_h):
    height, width = image.shape[:2]
    scale = min(limit_w / width, limit_h / height)
    panel = cv2.resize(image, (round(width * scale), round(height * scale)), interpolation=cv2.INTER_AREA)
    for box, color in boxes:
        x1, y1, x2, y2 = (round(value * scale) for value in box)
        cv2.rectangle(panel, (x1, y1), (x2, y2), color, 2, cv2.LINE_AA)
    return panel


def render_examples(frames_dir, reviewed, predictions, threshold, output):
    for clip, indexes in EXAMPLES.items():
        frames = [(name, frame) for name, frame in reviewed.items() if frame["video"] == clip]
        for index in indexes:
            name, frame = frames[index]
            image = load_image(frames_dir / name)
            pred = predictions[name]
            annotations = [(box, GROUND_TRUTH) for box in frame["boxes"]]
            annotations.extend((box, IGNORE) for box in frame["ignore"])
            detected = [(box, PREDICTION) for box, score in zip(pred["boxes"], pred["scores"]) if score >= threshold]
            limit_w, limit_h = (565, 770) if clip == "eval1" else (1200, 770)
            left = view(image, annotations, limit_w, limit_h)
            right = view(image, detected, limit_w, limit_h)
            height, width = left.shape[:2]
            horizontal = clip == "eval1"
            canvas_w = 2 * width + 56 if horizontal else width + 40
            canvas_h = height + 96 if horizontal else 2 * height + 144
            canvas = np.full((canvas_h, canvas_w, 3), (22, 24, 28), np.uint8)
            label(canvas, f"{clip.upper()} | {frame['time_s']:.2f} s", 20, 33, size=0.8)
            label(canvas, f"Reviewed vehicle boxes ({len(frame['boxes'])})", 20, 63, GROUND_TRUTH)
            if frame["ignore"]:
                label(canvas, "Gray = ignore", canvas_w - 145, 33, IGNORE)
            x, y = (width + 36, 76) if horizontal else (20, height + 124)
            label(canvas, f"Detector ({len(detected)} predictions above threshold)", x, y - 13, PREDICTION)
            canvas[76:76 + height, 20:20 + width] = left
            canvas[y:y + height, x:x + width] = right
            path = output / f"{Path(name).stem}.jpg"
            if not cv2.imwrite(str(path), canvas, [cv2.IMWRITE_JPEG_QUALITY, 90]):
                raise OSError(f"Cannot write {path}")


def render_demo(frames_dir, predictions, output):
    path = output / "demo.mp4"
    if path.exists():
        raise FileExistsError(path)
    with subprocess.Popen([
        "ffmpeg", "-v", "error", "-n", "-f", "rawvideo", "-pix_fmt", "bgr24",
        "-s", "1280x720", "-r", "10", "-i", "-", "-an", "-c:v", "libx264",
        "-crf", "20", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(path),
    ], stdin=subprocess.PIPE) as encoder:
        for clip, (start, end) in DEMO_WINDOWS.items():
            part = [(name, frame) for name, frame in predictions.items()
                    if name.startswith(clip + "/") and start <= round(frame["time_s"], 1) < end]
            if len(part) != round((end - start) * 10):
                raise ValueError(f"{clip}: missing 10 fps predictions for the demo")
            for name, frame in sorted(part, key=lambda item: item[1]["time_s"]):
                image = load_image(frames_dir / name)
                panel = view(image, [(box, PREDICTION) for box in frame["boxes"]], 1240, 620)
                canvas = np.full((720, 1280, 3), (22, 24, 28), np.uint8)
                height, width = panel.shape[:2]
                x, y = (1280 - width) // 2, 66 + (620 - height) // 2
                canvas[y:y + height, x:x + width] = panel
                label(canvas, f"{clip.upper()}  |  {frame['time_s']:.2f} s", 24, 34, size=0.82)
                label(canvas, "YOLO-FastestV2  |  10 fps sampling", 886, 34)
                label(canvas, f"{len(frame['boxes'])} detections above the fixed confidence threshold", 24, 700, PREDICTION)
                encoder.stdin.write(canvas.tobytes())
        encoder.stdin.close()
        if encoder.wait():
            raise RuntimeError("ffmpeg could not encode the demo")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--frame-results", required=True, type=Path)
    parser.add_argument("--dense-results", required=True, type=Path)
    parser.add_argument("--frames", type=Path, default=ROOT / LABEL_PREFIX)
    parser.add_argument("--dense-frames", type=Path, default=ROOT / "dataset/eval/frames-10fps")
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    normal = json.loads((args.frame_results / "report.json").read_text())
    dense = json.loads((args.dense_results / "report.json").read_text())
    if any(normal[key] != dense[key] for key in ("checkpoint_sha256", "confidence_threshold")):
        raise ValueError("The two eval runs must use the same checkpoint and threshold")
    cv2.setNumThreads(1)
    args.out.mkdir(parents=True, exist_ok=True)
    render_examples(args.frames, load_frames(args.frames, ROOT / "labels/eval_reviewed.json"),
                    json.loads((args.frame_results / "predictions.json").read_text()),
                    normal["confidence_threshold"], args.out)
    render_demo(args.dense_frames, json.loads((args.dense_results / "predictions.json").read_text()), args.out)


if __name__ == "__main__":
    main()
